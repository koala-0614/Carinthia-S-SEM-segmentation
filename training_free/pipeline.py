"""Core algorithms for the training-free SEM segmentation experiment."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image


class SamPredictorLike(Protocol):
    def set_image(self, image: np.ndarray) -> None: ...

    def predict(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        box: np.ndarray,
        multimask_output: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class AdaptiveConfig:
    high_threshold: float = 5.0
    low_high_ratio: float = 0.4
    closing_radius: int = 2
    min_component_area: int = 16


@dataclass(frozen=True)
class DensePromptConfig:
    threshold: float = 5.0
    temperature: float = 1.0
    logit_clip: float = 10.0


@dataclass(frozen=True)
class DenseBoxPromptConfig:
    threshold: float = 5.0
    temperature: float = 1.0
    logit_clip: float = 10.0
    box_threshold_ratio: float = 0.5
    box_margin: int = 8


@dataclass(frozen=True)
class ShapeRouterConfig:
    name: str = "balanced"
    component_threshold_ratio: float = 0.5
    box_margin: int = 8
    minimum_fill_ratio: float = 0.35
    maximum_elongation: float = 4.0
    maximum_box_fraction: float = 0.4
    minimum_dominance: float = 0.6


SHAPE_ROUTER_PRESETS = (
    ShapeRouterConfig(
        name="strict",
        minimum_fill_ratio=0.5,
        maximum_elongation=2.5,
        maximum_box_fraction=0.2,
        minimum_dominance=0.75,
    ),
    ShapeRouterConfig(name="balanced"),
    ShapeRouterConfig(
        name="loose",
        minimum_fill_ratio=0.2,
        maximum_elongation=6.0,
        maximum_box_fraction=0.6,
        minimum_dominance=0.45,
    ),
)


@dataclass(frozen=True)
class SelectorConfig:
    name: str = "balanced"
    core_weight: float = 2.0
    mass_weight: float = 1.0
    low_weight: float = 1.0
    edge_weight: float = 0.5
    area_weight: float = 0.25
    gate_margin: float = 0.05
    minimum_core_recall: float = 0.95
    minimum_area_ratio: float = 0.5
    maximum_area_ratio: float = 2.0


SELECTOR_PRESETS = (
    {"name": "heatmap", "core_weight": 2.0, "mass_weight": 2.0, "low_weight": 1.0,
     "edge_weight": 0.0, "area_weight": 0.25},
    {"name": "balanced", "core_weight": 2.0, "mass_weight": 1.0, "low_weight": 1.0,
     "edge_weight": 0.5, "area_weight": 0.25},
    {"name": "edge", "core_weight": 1.5, "mass_weight": 1.0, "low_weight": 0.5,
     "edge_weight": 1.0, "area_weight": 0.25},
)


def read_rows(data_root: Path) -> list[dict]:
    with (data_root / "carinthia-s.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def load_rgb(path: Path) -> np.ndarray:
    gray = load_gray(path)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def create_split_manifest(data_root: Path, seed: int = 42) -> dict:
    """Create deterministic defect calibration/test and normal reference/calibration/test roles."""
    rows = read_rows(data_root)
    rng = np.random.default_rng(seed)
    samples: list[dict] = []
    excluded: list[dict] = []

    for label in ("1", "2", "3", "4", "5"):
        group = sorted((row for row in rows if row["label"] == label), key=lambda x: x["filename"])
        order = rng.permutation(len(group))
        calibration_count = max(1, int(round(0.2 * len(group))))
        calibration_count = min(calibration_count, len(group) - 1)
        calibration_indices = set(int(index) for index in order[:calibration_count])
        for index, row in enumerate(group):
            samples.append({**row, "role": "defect_calibration" if index in calibration_indices else "defect_test"})

    clean_normal = []
    for row in sorted((row for row in rows if row["label"] == "6"), key=lambda x: x["filename"]):
        mask = load_gray(data_root / row["mask_path"])
        if np.any(mask > 127):
            excluded.append({**row, "reason": "label_6_nonempty_mask"})
        else:
            clean_normal.append(row)
    order = rng.permutation(len(clean_normal))
    reference_count = int(round(0.6 * len(clean_normal)))
    calibration_count = int(round(0.2 * len(clean_normal)))
    role_by_index = {}
    for index in order[:reference_count]:
        role_by_index[int(index)] = "normal_reference"
    for index in order[reference_count : reference_count + calibration_count]:
        role_by_index[int(index)] = "normal_calibration"
    for index in order[reference_count + calibration_count :]:
        role_by_index[int(index)] = "normal_test"
    for index, row in enumerate(clean_normal):
        samples.append({**row, "role": role_by_index[index]})

    samples.sort(key=lambda row: row["filename"])
    return {
        "schema_version": 1,
        "seed": seed,
        "policy": {
            "defect": "label-stratified 20% calibration / 80% test",
            "clean_normal": "60% reference / 20% calibration / 20% test",
        },
        "samples": samples,
        "excluded": excluded,
    }


def build_reference(data_root: Path, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    normal_images = [
        load_gray(data_root / row["image_path"])
        for row in rows
        if row["role"] == "normal_reference"
    ]
    if not normal_images:
        raise ValueError("Split contains no normal_reference samples")
    stack = np.stack(normal_images).astype(np.float32)
    template = np.median(stack, axis=0).astype(np.float32)
    mad = np.median(np.abs(stack - template[None]), axis=0).astype(np.float32)
    return template, mad


def difference_heatmap(
    image: np.ndarray,
    template: np.ndarray,
    mad: np.ndarray,
    sigma: float = 2.0,
    mad_floor: float = 2.0,
) -> np.ndarray:
    image_float = image.astype(np.float32)
    brightness_offset = float(np.median(image_float - template))
    robust_scale = 1.4826 * mad + mad_floor
    score = np.abs((image_float - brightness_offset) - template) / robust_scale
    if sigma > 0:
        score = cv2.GaussianBlur(score, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return score.astype(np.float32)


def dense_heatmap_logits(
    score: np.ndarray,
    config: DensePromptConfig,
    output_size: int = 256,
) -> np.ndarray:
    """Convert an absolute anomaly score into SAM's 1x256x256 dense logit prompt."""
    if config.temperature <= 0:
        raise ValueError("Dense prompt temperature must be positive")
    logits = (np.asarray(score, dtype=np.float32) - config.threshold) / config.temperature
    logits = np.clip(logits, -config.logit_clip, config.logit_clip)
    resized = cv2.resize(logits, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return resized[None].astype(np.float32)


def predict_dense_sam_from_set_image(
    predictor: SamPredictorLike,
    score: np.ndarray,
    config: DensePromptConfig,
) -> np.ndarray:
    """Predict from only a dense mask prompt after predictor.set_image()."""
    if not np.any(score >= config.threshold):
        return np.zeros(score.shape, dtype=bool)
    masks, _, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=None,
        mask_input=dense_heatmap_logits(score, config),
        multimask_output=False,
        return_logits=False,
    )
    return np.asarray(masks[0], dtype=bool)


def predict_dense_sam(
    predictor: SamPredictorLike,
    image_rgb: np.ndarray,
    score: np.ndarray,
    config: DensePromptConfig,
) -> np.ndarray:
    predictor.set_image(image_rgb)
    return predict_dense_sam_from_set_image(predictor, score, config)


def heatmap_coverage_box(
    score: np.ndarray,
    threshold: float,
    threshold_ratio: float = 0.5,
    margin: int = 8,
) -> np.ndarray | None:
    """Return one XYXY box covering all loose-threshold heatmap support."""
    if not 0 < threshold_ratio <= 1:
        raise ValueError("Box threshold ratio must be in (0, 1]")
    if margin < 0:
        raise ValueError("Box margin must be non-negative")
    support = np.asarray(score) >= threshold * threshold_ratio
    if not support.any():
        return None
    ys, xs = np.where(support)
    height, width = support.shape
    return np.asarray(
        [
            max(0, int(xs.min()) - margin),
            max(0, int(ys.min()) - margin),
            min(width - 1, int(xs.max()) + margin),
            min(height - 1, int(ys.max()) + margin),
        ],
        dtype=np.float32,
    )


def predict_dense_box_sam_from_set_image(
    predictor: SamPredictorLike,
    score: np.ndarray,
    config: DenseBoxPromptConfig,
) -> np.ndarray:
    """Predict from dense logits plus one box covering all heatmap support."""
    if not np.any(score >= config.threshold):
        return np.zeros(score.shape, dtype=bool)
    box = heatmap_coverage_box(
        score,
        config.threshold,
        config.box_threshold_ratio,
        config.box_margin,
    )
    if box is None:
        return np.zeros(score.shape, dtype=bool)
    dense_config = DensePromptConfig(
        threshold=config.threshold,
        temperature=config.temperature,
        logit_clip=config.logit_clip,
    )
    masks, _, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box,
        mask_input=dense_heatmap_logits(score, dense_config),
        multimask_output=False,
        return_logits=False,
    )
    return np.asarray(masks[0], dtype=bool)


def predict_dense_box_sam(
    predictor: SamPredictorLike,
    image_rgb: np.ndarray,
    score: np.ndarray,
    config: DenseBoxPromptConfig,
) -> np.ndarray:
    predictor.set_image(image_rgb)
    return predict_dense_box_sam_from_set_image(predictor, score, config)


def dominant_component_geometry(
    score: np.ndarray,
    dense_config: DensePromptConfig,
    router: ShapeRouterConfig,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """Describe and tightly box the dominant loose-threshold component."""
    if not 0 < router.component_threshold_ratio <= 1:
        raise ValueError("Component threshold ratio must be in (0, 1]")
    if router.box_margin < 0:
        raise ValueError("Box margin must be non-negative")
    support = np.asarray(score) >= dense_config.threshold * router.component_threshold_ratio
    count, labels = cv2.connectedComponents(support.astype(np.uint8), connectivity=8)
    empty = {
        "fill_ratio": 0.0,
        "elongation": 0.0,
        "box_fraction": 0.0,
        "dominance": 0.0,
    }
    if count <= 1:
        return None, empty

    loose_threshold = dense_config.threshold * router.component_threshold_ratio
    ranked = []
    for component_index in range(1, count):
        component = labels == component_index
        mass = float(np.maximum(np.asarray(score)[component] - loose_threshold, 0.0).sum())
        ranked.append((mass, int(component.sum()), component_index))
    _, component_area, selected_index = max(ranked)
    component = labels == selected_index
    ys, xs = np.where(component)
    height, width = component.shape
    raw_width = int(xs.max() - xs.min() + 1)
    raw_height = int(ys.max() - ys.min() + 1)
    x0 = max(0, int(xs.min()) - router.box_margin)
    y0 = max(0, int(ys.min()) - router.box_margin)
    x1 = min(width - 1, int(xs.max()) + router.box_margin)
    y1 = min(height - 1, int(ys.max()) + router.box_margin)
    box = np.asarray([x0, y0, x1, y1], dtype=np.float32)
    features = {
        "fill_ratio": float(component_area / (raw_width * raw_height)),
        "elongation": float(max(raw_width / raw_height, raw_height / raw_width)),
        "box_fraction": float((x1 - x0 + 1) * (y1 - y0 + 1) / (height * width)),
        "dominance": float(component_area / max(int(support.sum()), 1)),
    }
    return box, features


def should_use_component_box(features: dict[str, float], router: ShapeRouterConfig) -> bool:
    return bool(
        features["fill_ratio"] >= router.minimum_fill_ratio
        and features["elongation"] <= router.maximum_elongation
        and features["box_fraction"] <= router.maximum_box_fraction
        and features["dominance"] >= router.minimum_dominance
    )


def predict_dense_component_box_sam_from_set_image(
    predictor: SamPredictorLike,
    score: np.ndarray,
    dense_config: DensePromptConfig,
    router: ShapeRouterConfig,
) -> tuple[np.ndarray, dict[str, float]]:
    """Always apply the dominant component box; used to calibrate the router."""
    if not np.any(score >= dense_config.threshold):
        return np.zeros(score.shape, dtype=bool), {
            "fill_ratio": 0.0,
            "elongation": 0.0,
            "box_fraction": 0.0,
            "dominance": 0.0,
        }
    box, features = dominant_component_geometry(score, dense_config, router)
    if box is None:
        return np.zeros(score.shape, dtype=bool), features
    masks, _, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box,
        mask_input=dense_heatmap_logits(score, dense_config),
        multimask_output=False,
        return_logits=False,
    )
    return np.asarray(masks[0], dtype=bool), features


def predict_shape_routed_sam_from_set_image(
    predictor: SamPredictorLike,
    score: np.ndarray,
    dense_config: DensePromptConfig,
    router: ShapeRouterConfig,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """Use component box+dense only for compact heatmaps, else dense-only."""
    if not np.any(score >= dense_config.threshold):
        return np.zeros(score.shape, dtype=bool), {
            "used_box": False,
            "fill_ratio": 0.0,
            "elongation": 0.0,
            "box_fraction": 0.0,
            "dominance": 0.0,
        }
    box, features = dominant_component_geometry(score, dense_config, router)
    use_box = box is not None and should_use_component_box(features, router)
    masks, _, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box if use_box else None,
        mask_input=dense_heatmap_logits(score, dense_config),
        multimask_output=False,
        return_logits=False,
    )
    return np.asarray(masks[0], dtype=bool), {"used_box": bool(use_box), **features}


def predict_shape_routed_sam(
    predictor: SamPredictorLike,
    image_rgb: np.ndarray,
    score: np.ndarray,
    dense_config: DensePromptConfig,
    router: ShapeRouterConfig,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    predictor.set_image(image_rgb)
    return predict_shape_routed_sam_from_set_image(predictor, score, dense_config, router)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    inverse = (~mask).astype(np.uint8)
    count, labels = cv2.connectedComponents(inverse, connectivity=8)
    if count <= 1:
        return mask.copy()
    border_labels = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
    holes = np.ones(mask.shape, dtype=bool)
    for label in border_labels:
        holes[labels == label] = False
    return mask | holes


def _remove_small(mask: np.ndarray, minimum_area: int) -> np.ndarray:
    if minimum_area <= 0:
        return mask.astype(bool, copy=True)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    result = np.zeros(mask.shape, dtype=bool)
    for component in range(1, count):
        if int(stats[component, cv2.CC_STAT_AREA]) >= minimum_area:
            result[labels == component] = True
    return result


def adaptive_mask(score: np.ndarray, config: AdaptiveConfig) -> np.ndarray:
    """Hysteresis-grow every low-threshold component containing a high-score seed."""
    high = score >= config.high_threshold
    allowed = score >= config.high_threshold * config.low_high_ratio
    count, labels = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=8)
    if count <= 1 or not high.any():
        return np.zeros(score.shape, dtype=bool)
    selected_labels = np.unique(labels[high])
    selected_labels = selected_labels[selected_labels != 0]
    mask = np.isin(labels, selected_labels)
    if config.closing_radius > 0:
        size = 2 * config.closing_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    return _remove_small(_fill_holes(mask), config.min_component_area)


def mask_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    intersection = int(np.logical_and(prediction, target).sum())
    pred_area = int(prediction.sum())
    target_area = int(target.sum())
    union = pred_area + target_area - intersection
    return {
        "dice": float(2 * intersection / max(pred_area + target_area, 1)),
        "iou": float(intersection / max(union, 1)),
        "precision": float(intersection / max(pred_area, 1)),
        "recall": float(intersection / max(target_area, 1)),
        "predicted_fraction": float(prediction.mean()),
    }


def calibration_objective(sample_metrics: list[dict]) -> float:
    defects = [item for item in sample_metrics if int(item["label"]) != 6]
    if not defects:
        return 0.0
    image_mean = float(np.mean([item["dice"] for item in defects]))
    label_means = [
        np.mean([item["dice"] for item in defects if int(item["label"]) == label])
        for label in range(1, 6)
        if any(int(item["label"]) == label for item in defects)
    ]
    return float(0.5 * image_mean + 0.5 * np.mean(label_means))


def component_masks(mask: np.ndarray, score: np.ndarray, limit: int = 3) -> list[np.ndarray]:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    components = []
    for component in range(1, count):
        value = labels == component
        components.append((float(score[value].sum()), value))
    components.sort(key=lambda item: item[0], reverse=True)
    return [value for _, value in components[:limit]]


def _sample_separated_points(
    objective: np.ndarray,
    valid: np.ndarray,
    count: int,
    maximize: bool,
    suppression_radius: int = 8,
) -> list[tuple[int, int]]:
    available = valid.astype(np.uint8, copy=True)
    points = []
    for _ in range(count):
        if not np.any(available):
            break
        ranked = np.where(available.astype(bool), objective, -np.inf if maximize else np.inf)
        flat = int(np.argmax(ranked) if maximize else np.argmin(ranked))
        y, x = np.unravel_index(flat, ranked.shape)
        if not np.isfinite(ranked[y, x]):
            break
        points.append((int(x), int(y)))
        cv2.circle(available, (int(x), int(y)), suppression_radius, 0, -1)
    return points


def _expanded_box(component: np.ndarray, margin: int = 8) -> np.ndarray:
    ys, xs = np.where(component)
    height, width = component.shape
    return np.array([[max(0, xs.min() - margin), max(0, ys.min() - margin),
                      min(width - 1, xs.max() + margin), min(height - 1, ys.max() + margin)]],
                    dtype=np.float32)


def sam_component_candidates(
    predictor: SamPredictorLike,
    component: np.ndarray,
    score: np.ndarray,
    config: AdaptiveConfig,
) -> list[np.ndarray]:
    positive_valid = component & (score >= config.high_threshold)
    if not positive_valid.any():
        positive_valid = component
    positive = _sample_separated_points(score, positive_valid, 3, True)
    radius = max(config.closing_radius + 4, 6)
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    ring = cv2.dilate(component.astype(np.uint8), kernel).astype(bool) & ~component
    negative_valid = ring & (score < config.high_threshold * config.low_high_ratio)
    negative = _sample_separated_points(score, negative_valid, 3, False)
    points = positive + negative
    labels = [1] * len(positive) + [0] * len(negative)
    masks, _, _ = predictor.predict(
        point_coords=np.asarray(points, dtype=np.float32),
        point_labels=np.asarray(labels, dtype=np.int32),
        box=_expanded_box(component),
        multimask_output=True,
    )
    return [np.asarray(mask, dtype=bool) for mask in masks]


def normalized_edge_map(image_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)
    scale = float(np.percentile(edge, 99.0))
    return np.clip(edge / max(scale, 1e-6), 0.0, 1.0)


def candidate_features(
    candidate: np.ndarray,
    base_component: np.ndarray,
    score: np.ndarray,
    edge: np.ndarray,
    config: AdaptiveConfig,
) -> dict[str, float]:
    core = base_component & (score >= config.high_threshold)
    if not core.any():
        core = base_component
    low = score < config.high_threshold * config.low_high_ratio
    positive_mass = np.maximum(score - config.high_threshold * config.low_high_ratio, 0.0)
    boundary = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_GRADIENT,
                                np.ones((3, 3), dtype=np.uint8)).astype(bool)
    base_area = max(int(base_component.sum()), 1)
    candidate_area = int(candidate.sum())
    return {
        "core_recall": float(np.logical_and(candidate, core).sum() / max(int(core.sum()), 1)),
        "mass_coverage": float(positive_mass[candidate].sum() / max(float(positive_mass[base_component].sum()), 1e-8)),
        "low_contamination": float(np.logical_and(candidate, low).sum() / max(candidate_area, 1)),
        "edge_alignment": float(edge[boundary].mean()) if boundary.any() else 0.0,
        "area_ratio": float(candidate_area / base_area),
    }


def proxy_score(features: dict[str, float], selector: SelectorConfig) -> float:
    area_penalty = abs(math.log(max(features["area_ratio"], 1e-8)))
    return float(
        selector.core_weight * features["core_recall"]
        + selector.mass_weight * min(features["mass_coverage"], 1.5)
        - selector.low_weight * features["low_contamination"]
        + selector.edge_weight * features["edge_alignment"]
        - selector.area_weight * area_penalty
    )


def select_component_candidate(
    base_component: np.ndarray,
    candidates: list[np.ndarray],
    score: np.ndarray,
    edge: np.ndarray,
    adaptive: AdaptiveConfig,
    selector: SelectorConfig,
) -> np.ndarray:
    base_features = candidate_features(base_component, base_component, score, edge, adaptive)
    base_score = proxy_score(base_features, selector)
    best_mask = base_component
    best_score = base_score
    for candidate in candidates:
        features = candidate_features(candidate, base_component, score, edge, adaptive)
        if features["core_recall"] < selector.minimum_core_recall:
            continue
        if not selector.minimum_area_ratio <= features["area_ratio"] <= selector.maximum_area_ratio:
            continue
        value = proxy_score(features, selector)
        if value > best_score:
            best_score = value
            best_mask = candidate
    return best_mask if best_score >= base_score + selector.gate_margin else base_component


def refine_with_sam_candidates(
    base_mask: np.ndarray,
    score: np.ndarray,
    image_rgb: np.ndarray,
    predictor: SamPredictorLike,
    adaptive: AdaptiveConfig,
    selector: SelectorConfig,
    component_limit: int = 3,
) -> np.ndarray:
    predictor.set_image(image_rgb)
    result = base_mask.copy()
    edge = normalized_edge_map(image_rgb)
    for component in component_masks(base_mask, score, component_limit):
        candidates = sam_component_candidates(predictor, component, score, adaptive)
        selected = select_component_candidate(component, candidates, score, edge, adaptive, selector)
        result[component] = False
        result |= selected
    return result


def selector_grid() -> list[SelectorConfig]:
    return [
        SelectorConfig(**preset, gate_margin=gate, minimum_core_recall=core)
        for preset in SELECTOR_PRESETS
        for gate in (0.0, 0.05, 0.1)
        for core in (0.9, 0.95)
    ]


def config_to_dict(config: AdaptiveConfig | SelectorConfig) -> dict:
    return asdict(config)
