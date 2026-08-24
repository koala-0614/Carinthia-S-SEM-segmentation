"""GT-free features and conservative calibration for the CPU mask selector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .pipeline import (
    AdaptiveConfig,
    DensePromptConfig,
    ShapeRouterConfig,
    calibration_objective,
    dominant_component_geometry,
    normalized_edge_map,
)


FEATURE_NAMES = (
    "geometry_fill_ratio",
    "geometry_elongation",
    "geometry_box_fraction",
    "geometry_dominance",
    "tight_sam_predicted_iou",
    "tight_sam_quality_missing",
    "tight_area_fraction",
    "adaptive_area_fraction",
    "adaptive_to_tight_area_ratio",
    "mask_iou",
    "tight_contained_by_adaptive",
    "adaptive_contained_by_tight",
    "disagreement_fraction",
    "tight_core_coverage",
    "adaptive_core_coverage",
    "tight_mass_coverage",
    "adaptive_mass_coverage",
    "tight_low_contamination",
    "adaptive_low_contamination",
    "tight_edge_alignment",
    "adaptive_edge_alignment",
    "residual_component_count",
    "residual_area_fraction",
    "residual_largest_area_fraction",
    "residual_mass_fraction",
    "residual_min_distance",
    "residual_mean_distance",
)


@dataclass(frozen=True)
class SelectorChoice:
    model_name: str
    margin: float
    retained: bool


def _candidate_features(
    mask: np.ndarray,
    score: np.ndarray,
    edge: np.ndarray,
    adaptive: AdaptiveConfig,
) -> dict[str, float]:
    mask = np.asarray(mask, dtype=bool)
    high = score >= adaptive.high_threshold
    low_threshold = adaptive.high_threshold * adaptive.low_high_ratio
    low = score < low_threshold
    mass = np.maximum(score - low_threshold, 0.0)
    boundary = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
    ).astype(bool)
    area = int(mask.sum())
    return {
        "area_fraction": float(mask.mean()),
        "core_coverage": float(np.logical_and(mask, high).sum() / max(int(high.sum()), 1)),
        "mass_coverage": float(mass[mask].sum() / max(float(mass.sum()), 1e-8)),
        "low_contamination": float(np.logical_and(mask, low).sum() / max(area, 1)),
        "edge_alignment": float(edge[boundary].mean()) if boundary.any() else 0.0,
    }


def _residual_features(
    tight: np.ndarray,
    adaptive_mask: np.ndarray,
    score: np.ndarray,
    low_threshold: float,
) -> dict[str, float]:
    residual = np.asarray(adaptive_mask, bool) & ~np.asarray(tight, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        residual.astype(np.uint8), connectivity=8
    )
    component_count = max(count - 1, 0)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if component_count else 0
    mass = np.maximum(score - low_threshold, 0.0)
    height, width = residual.shape
    diagonal = max(math.hypot(height, width), 1.0)
    if not residual.any():
        minimum_distance = mean_distance = 0.0
    elif np.asarray(tight, bool).any():
        distance = cv2.distanceTransform((~np.asarray(tight, bool)).astype(np.uint8), cv2.DIST_L2, 3)
        minimum_distance = float(distance[residual].min() / diagonal)
        mean_distance = float(distance[residual].mean() / diagonal)
    else:
        minimum_distance = mean_distance = 1.0
    return {
        "residual_component_count": float(component_count),
        "residual_area_fraction": float(residual.mean()),
        "residual_largest_area_fraction": float(largest / residual.size),
        "residual_mass_fraction": float(mass[residual].sum() / max(float(mass.sum()), 1e-8)),
        "residual_min_distance": minimum_distance,
        "residual_mean_distance": mean_distance,
    }


def extract_selector_features(
    image: np.ndarray,
    score: np.ndarray,
    tight: np.ndarray,
    adaptive_mask: np.ndarray,
    sam_predicted_iou: float | None,
    dense: DensePromptConfig,
    router: ShapeRouterConfig,
    adaptive: AdaptiveConfig,
) -> dict[str, float]:
    """Build the same fixed, GT-free schema for calibration and test."""
    tight = np.asarray(tight, dtype=bool)
    adaptive_mask = np.asarray(adaptive_mask, dtype=bool)
    _, geometry = dominant_component_geometry(score, dense, router)
    image_rgb = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_GRAY2RGB)
    edge = normalized_edge_map(image_rgb)
    tight_features = _candidate_features(tight, score, edge, adaptive)
    adaptive_features = _candidate_features(adaptive_mask, score, edge, adaptive)
    intersection = int(np.logical_and(tight, adaptive_mask).sum())
    union = int(np.logical_or(tight, adaptive_mask).sum())
    tight_area = int(tight.sum())
    adaptive_area = int(adaptive_mask.sum())
    quality_missing = sam_predicted_iou is None or not np.isfinite(sam_predicted_iou)
    values = {
        **{f"geometry_{key}": float(geometry[key]) for key in geometry},
        "tight_sam_predicted_iou": 0.0 if quality_missing else float(sam_predicted_iou),
        "tight_sam_quality_missing": float(quality_missing),
        "tight_area_fraction": tight_features["area_fraction"],
        "adaptive_area_fraction": adaptive_features["area_fraction"],
        "adaptive_to_tight_area_ratio": float(adaptive_area / max(tight_area, 1)),
        "mask_iou": float(intersection / max(union, 1)),
        "tight_contained_by_adaptive": float(intersection / max(tight_area, 1)),
        "adaptive_contained_by_tight": float(intersection / max(adaptive_area, 1)),
        "disagreement_fraction": float(np.logical_xor(tight, adaptive_mask).mean()),
        "tight_core_coverage": tight_features["core_coverage"],
        "adaptive_core_coverage": adaptive_features["core_coverage"],
        "tight_mass_coverage": tight_features["mass_coverage"],
        "adaptive_mass_coverage": adaptive_features["mass_coverage"],
        "tight_low_contamination": tight_features["low_contamination"],
        "adaptive_low_contamination": adaptive_features["low_contamination"],
        "tight_edge_alignment": tight_features["edge_alignment"],
        "adaptive_edge_alignment": adaptive_features["edge_alignment"],
        **_residual_features(
            tight,
            adaptive_mask,
            score,
            adaptive.high_threshold * adaptive.low_high_ratio,
        ),
    }
    if tuple(values) != FEATURE_NAMES:
        raise RuntimeError("Selector feature schema/order changed")
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Selector features must all be finite")
    return values


def deterministic_label_folds(labels: np.ndarray, folds: int = 5, seed: int = 42) -> np.ndarray:
    """Assign each label cyclically after deterministic shuffling, including rare labels."""
    labels = np.asarray(labels, dtype=int)
    assignments = np.full(len(labels), -1, dtype=int)
    rng = np.random.default_rng(seed)
    offset = 0
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        indices = indices[rng.permutation(len(indices))]
        for position, index in enumerate(indices):
            assignments[index] = (position + offset) % folds
        offset = (offset + len(indices)) % folds
    if np.any(assignments < 0) or any(not np.any(assignments == fold) for fold in range(folds)):
        raise RuntimeError("Failed to construct nonempty deterministic folds")
    return assignments


def selected_metrics(
    base_metrics: list[dict], adaptive_metrics: list[dict], switch: np.ndarray
) -> list[dict]:
    return [dict(adaptive_metrics[i] if switch[i] else base_metrics[i]) for i in range(len(switch))]


def summarize_calibration(metrics: list[dict]) -> dict:
    labels = sorted({int(item["label"]) for item in metrics})
    by_label = {
        str(label): {
            "count": sum(int(item["label"]) == label for item in metrics),
            "mean_iou": float(np.mean([item["iou"] for item in metrics if int(item["label"]) == label])),
            "mean_dice": float(np.mean([item["dice"] for item in metrics if int(item["label"]) == label])),
        }
        for label in labels
    }
    return {
        "count": len(metrics),
        "objective": calibration_objective(metrics),
        "mean_iou": float(np.mean([item["iou"] for item in metrics])),
        "mean_dice": float(np.mean([item["dice"] for item in metrics])),
        "label_macro_iou": float(np.mean([item["mean_iou"] for item in by_label.values()])),
        "label_macro_dice": float(np.mean([item["mean_dice"] for item in by_label.values()])),
        "by_label": by_label,
    }


def passes_retention(candidate: dict, baseline: dict, reliable_labels=(1, 3, 4)) -> bool:
    if candidate["objective"] <= baseline["objective"] or candidate["mean_iou"] <= baseline["mean_iou"]:
        return False
    return all(
        candidate["by_label"][str(label)]["mean_iou"]
        >= baseline["by_label"][str(label)]["mean_iou"] - 0.02
        for label in reliable_labels
    )


def oof_predictions(
    features: np.ndarray,
    target: np.ndarray,
    folds: np.ndarray,
    factory: Callable[[], object],
    classification: bool,
) -> np.ndarray:
    result = np.zeros(len(features), dtype=float)
    for fold in sorted(np.unique(folds)):
        train = folds != fold
        validation = folds == fold
        model = factory()
        model.fit(features[train], (target[train] > 0).astype(int) if classification else target[train])
        if classification:
            result[validation] = model.predict_proba(features[validation])[:, 1]
        else:
            result[validation] = model.predict(features[validation])
    return result
