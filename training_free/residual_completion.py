"""Conservative component-wise completion of a tight SAM mask."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ResidualGate:
    name: str
    maximum_component_area_fraction: float
    maximum_total_added_fraction: float
    maximum_low_contamination: float
    maximum_mean_distance: float
    minimum_parent_overlap: float
    minimum_core_fraction: float
    minimum_mean_score: float


RESIDUAL_GATES = (
    ResidualGate("adjacent_tiny", 0.010, 0.020, 0.05, 0.010, 0.02, 0.005, 5.5),
    ResidualGate("adjacent_small", 0.025, 0.040, 0.10, 0.015, 0.01, 0.005, 5.0),
    ResidualGate("core_strict", 0.050, 0.060, 0.05, 0.025, 0.00, 0.020, 6.0),
    ResidualGate("overlap_strict", 0.050, 0.060, 0.10, 0.010, 0.20, 0.005, 5.5),
)


def residual_components(
    tight: np.ndarray,
    adaptive: np.ndarray,
    score: np.ndarray,
    high_threshold: float = 10.0,
    low_threshold: float = 5.5,
) -> list[tuple[np.ndarray, dict[str, float]]]:
    """Return outside regions and GT-free features of their parent adaptive components."""
    tight = np.asarray(tight, bool)
    adaptive = np.asarray(adaptive, bool)
    count, labels = cv2.connectedComponents(adaptive.astype(np.uint8), connectivity=8)
    height, width = tight.shape
    diagonal = max(math.hypot(height, width), 1.0)
    distance = cv2.distanceTransform((~tight).astype(np.uint8), cv2.DIST_L2, 3) if tight.any() else None
    values = []
    for component_index in range(1, count):
        parent = labels == component_index
        outside = parent & ~tight
        if not outside.any():
            continue
        ys, xs = np.where(outside)
        box_area = int((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
        contours, _ = cv2.findContours(
            outside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
        outside_area = int(outside.sum())
        low = score[outside] < low_threshold
        features = {
            "outside_area_fraction": float(outside.mean()),
            "parent_overlap_fraction": float(np.logical_and(parent, tight).sum() / max(int(parent.sum()), 1)),
            "minimum_distance": float(distance[outside].min() / diagonal) if distance is not None else 1.0,
            "mean_distance": float(distance[outside].mean() / diagonal) if distance is not None else 1.0,
            "core_fraction": float(np.mean(score[outside] >= high_threshold)),
            "positive_mass": float(np.maximum(score[outside] - low_threshold, 0.0).sum()),
            "mean_score": float(score[outside].mean()),
            "maximum_score": float(score[outside].max()),
            "low_contamination": float(low.mean()),
            "elongation": float(max((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1), (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1))),
            "fill_ratio": float(outside_area / max(box_area, 1)),
            "thickness": float(2.0 * outside_area / max(perimeter, 1.0) / max(min(height, width), 1)),
        }
        values.append((outside, features))
    values.sort(key=lambda item: (item[1]["positive_mass"], item[1]["outside_area_fraction"]), reverse=True)
    return values


def component_passes(features: dict[str, float], gate: ResidualGate) -> bool:
    anchored = (
        features["parent_overlap_fraction"] >= gate.minimum_parent_overlap
        or features["mean_distance"] <= gate.maximum_mean_distance
    )
    return bool(
        anchored
        and features["outside_area_fraction"] <= gate.maximum_component_area_fraction
        and features["low_contamination"] <= gate.maximum_low_contamination
        and features["core_fraction"] >= gate.minimum_core_fraction
        and features["mean_score"] >= gate.minimum_mean_score
    )


def complete_with_residuals(
    tight: np.ndarray,
    adaptive: np.ndarray,
    score: np.ndarray,
    gate: ResidualGate,
    high_threshold: float = 10.0,
    low_threshold: float = 5.5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Add whole accepted outside components without ever removing tight pixels."""
    tight = np.asarray(tight, bool)
    result = tight.copy()
    accepted = 0
    considered = 0
    maximum_added = int(math.floor(gate.maximum_total_added_fraction * tight.size))
    for outside, features in residual_components(tight, adaptive, score, high_threshold, low_threshold):
        considered += 1
        area = int(outside.sum())
        if component_passes(features, gate) and int((result & ~tight).sum()) + area <= maximum_added:
            result |= outside
            accepted += 1
    return result, {
        "residual_components_considered": float(considered),
        "residual_components_added": float(accepted),
        "added_fraction": float(np.logical_and(result, ~tight).mean()),
    }


def gate_to_dict(gate: ResidualGate) -> dict:
    return asdict(gate)
