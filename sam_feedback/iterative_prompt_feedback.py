"""Training-free anomaly mask candidates from a heatmap and SAM.

This implements Sections 3.2-3.4 of "Training-Free Anomaly Segmentation
via Iterative SAM Prompt Feedback from Anomaly Heatmaps". Hyperparameters
whose numeric values are not specified in the paper are explicit in
FeedbackConfig and exposed by the CLI.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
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
class FeedbackConfig:
    # The upstream SEM difference map is already Gaussian-smoothed. Set this
    # above zero when consuming an unsmoothed anomaly map such as raw MuSc.
    smooth_radius: int = 0
    red_core_high_percentile: float = 99.5
    red_core_low_percentile: float = 99.0
    box_margin: int = 8
    feedback_high_percentile: float = 80.0
    feedback_low_percentile: float = 20.0
    under_threshold: float = 0.15
    over_threshold: float = 0.15
    decision_margin: float = 0.05
    morphology_radius: int = 5
    feedback_steps: int = 3


@dataclass
class PromptState:
    box: list[int]
    positive_points: list[list[int]]
    negative_points: list[list[int]]
    decisions: list[dict]


def write_json_atomic(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim == 3:
        heatmap = np.squeeze(heatmap)
    if heatmap.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap, got shape {heatmap.shape}")
    if not np.isfinite(heatmap).all():
        raise ValueError("Heatmap contains NaN or infinite values")
    low = float(heatmap.min())
    high = float(heatmap.max())
    if high <= low:
        return np.zeros_like(heatmap, dtype=np.float32)
    return (heatmap - low) / (high - low)


def smooth_heatmap(heatmap: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return heatmap.astype(np.float32, copy=True)
    kernel_size = 2 * radius + 1
    return cv2.blur(
        heatmap.astype(np.float32),
        (kernel_size, kernel_size),
        borderType=cv2.BORDER_REFLECT,
    )


def _component_containing(mask: np.ndarray, seed_yx: tuple[int, int]) -> np.ndarray:
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        result = np.zeros_like(mask, dtype=bool)
        result[seed_yx] = True
        return result
    component_id = int(labels[seed_yx])
    if component_id == 0:
        result = np.zeros_like(mask, dtype=bool)
        result[seed_yx] = True
        return result
    return labels == component_id


def generate_red_core_prompt(
    smoothed: np.ndarray,
    config: FeedbackConfig,
) -> tuple[np.ndarray, tuple[int, int], np.ndarray]:
    """Return SAM box [x0,y0,x1,y1], seed (x,y), and red-core mask."""
    height, width = smoothed.shape
    seed_yx = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    high = float(np.percentile(smoothed, config.red_core_high_percentile))
    low = float(np.percentile(smoothed, config.red_core_low_percentile))
    if low > high:
        low, high = high, low

    # Hysteresis anchored at the global maximum: retain only the low-threshold
    # connected component containing a high-confidence seed.
    low_response = smoothed >= low
    red_core = _component_containing(low_response, seed_yx)
    if smoothed[seed_yx] < high:
        red_core[:] = False
        red_core[seed_yx] = True

    ys, xs = np.where(red_core)
    margin = config.box_margin
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(width - 1, int(xs.max()) + margin)
    y1 = min(height - 1, int(ys.max()) + margin)
    box = np.array([x0, y0, x1, y1], dtype=np.float32)
    seed_xy = (int(seed_yx[1]), int(seed_yx[0]))
    return box, seed_xy, red_core


def _box_mask(shape: tuple[int, int], box: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = np.round(box).astype(int)
    result = np.zeros(shape, dtype=bool)
    result[y0 : y1 + 1, x0 : x1 + 1] = True
    return result


def mismatch_scores(
    mask: np.ndarray,
    smoothed: np.ndarray,
    box: np.ndarray,
    config: FeedbackConfig,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    inside_box = _box_mask(smoothed.shape, box)
    values = smoothed[inside_box]
    high_threshold = float(np.percentile(values, config.feedback_high_percentile))
    low_threshold = float(np.percentile(values, config.feedback_low_percentile))
    high_region = inside_box & (smoothed >= high_threshold)
    low_region = inside_box & (smoothed <= low_threshold)

    outside_mask = inside_box & ~mask
    heatmap_mass = float(smoothed[inside_box].sum())
    missing_mass = float(smoothed[outside_mask].sum()) / max(heatmap_mass, 1e-8)
    missing_high = float(np.logical_and(high_region, ~mask).sum()) / max(
        int(high_region.sum()), 1
    )
    under_score = max(missing_mass, missing_high)
    mask_in_box = mask & inside_box
    over_score = float(np.logical_and(mask_in_box, low_region).sum()) / max(
        int(mask_in_box.sum()), 1
    )
    return under_score, over_score, high_region, low_region


def choose_feedback_type(under_score: float, over_score: float, config: FeedbackConfig) -> str:
    if (
        under_score >= config.under_threshold
        and under_score >= over_score - config.decision_margin
    ):
        return "positive"
    if over_score >= config.over_threshold:
        return "negative"
    return "negative"


def _morphology(mask: np.ndarray, radius: int, operation: str) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    kernel_size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    op = cv2.MORPH_DILATE if operation == "dilate" else cv2.MORPH_ERODE
    return cv2.morphologyEx(mask.astype(np.uint8), op, kernel).astype(bool)


def select_feedback_point(
    feedback_type: str,
    mask: np.ndarray,
    smoothed: np.ndarray,
    box: np.ndarray,
    config: FeedbackConfig,
    used_points: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    inside_box = _box_mask(smoothed.shape, box)
    available = np.ones(smoothed.shape, dtype=np.uint8)
    for x, y in used_points or []:
        cv2.circle(available, (x, y), max(config.morphology_radius, 1), 0, -1)
    available = available.astype(bool)
    if feedback_type == "positive":
        blocked = _morphology(mask, config.morphology_radius, "dilate")
        search = inside_box & ~blocked & available
        if not search.any():
            search = inside_box & ~mask & available
        objective = np.where(search, smoothed, -np.inf)
        if not np.isfinite(objective).any():
            return None
        y, x = np.unravel_index(int(np.argmax(objective)), objective.shape)
    else:
        eroded = _morphology(mask, config.morphology_radius, "erode")
        search = inside_box & eroded & available
        if not search.any():
            search = inside_box & mask & available
        objective = np.where(search, smoothed, np.inf)
        if not np.isfinite(objective).any():
            return None
        y, x = np.unravel_index(int(np.argmin(objective)), objective.shape)
    return int(x), int(y)


def predict_mask(
    predictor: SamPredictorLike,
    box: np.ndarray,
    positive_points: list[tuple[int, int]],
    negative_points: list[tuple[int, int]],
) -> np.ndarray:
    points = positive_points + negative_points
    labels = [1] * len(positive_points) + [0] * len(negative_points)
    masks, _, _ = predictor.predict(
        point_coords=np.asarray(points, dtype=np.float32),
        point_labels=np.asarray(labels, dtype=np.int32),
        box=box[None, :],
        multimask_output=False,
    )
    return np.asarray(masks[0], dtype=bool)


def iterative_prompt_feedback(
    predictor: SamPredictorLike,
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    config: FeedbackConfig,
) -> tuple[list[np.ndarray], PromptState, np.ndarray, np.ndarray]:
    if image_rgb.shape[:2] != heatmap.shape[-2:]:
        raise ValueError(f"Image {image_rgb.shape[:2]} and heatmap {heatmap.shape} differ")

    normalized = normalize_heatmap(heatmap)
    smoothed = smooth_heatmap(normalized, config.smooth_radius)
    box, seed_xy, red_core = generate_red_core_prompt(smoothed, config)
    positive_points = [seed_xy]
    negative_points: list[tuple[int, int]] = []
    decisions = []

    predictor.set_image(image_rgb)
    candidates = [predict_mask(predictor, box, positive_points, negative_points)]
    for step in range(1, config.feedback_steps + 1):
        current = candidates[-1]
        under, over, _, _ = mismatch_scores(current, smoothed, box, config)
        feedback_type = choose_feedback_type(under, over, config)
        point = select_feedback_point(
            feedback_type,
            current,
            smoothed,
            box,
            config,
            used_points=positive_points + negative_points,
        )
        if point is None:
            decisions.append(
                {"step": step, "type": feedback_type, "point": None, "under": under, "over": over}
            )
            candidates.append(current.copy())
            continue
        if feedback_type == "positive":
            positive_points.append(point)
        else:
            negative_points.append(point)
        decisions.append(
            {"step": step, "type": feedback_type, "point": list(point), "under": under, "over": over}
        )
        candidates.append(predict_mask(predictor, box, positive_points, negative_points))

    state = PromptState(
        box=np.round(box).astype(int).tolist(),
        positive_points=[list(point) for point in positive_points],
        negative_points=[list(point) for point in negative_points],
        decisions=decisions,
    )
    return candidates, state, smoothed, red_core


def load_sam_predictor(checkpoint: Path, model_type: str, device: str) -> SamPredictorLike:
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as error:
        raise RuntimeError(
            "segment-anything is not installed. Install heatmaps/requirements-sam.txt first."
        ) from error

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM checkpoint does not exist: {checkpoint}")
    print(f"loading SAM {model_type} on {device}")
    if device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam)


def load_sem_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def intersection_over_union(mask: np.ndarray, gt: np.ndarray) -> float:
    union = np.logical_or(mask, gt).sum()
    return float(np.logical_and(mask, gt).sum() / max(int(union), 1))


def save_sample(
    output_dir: Path,
    stem: str,
    image_rgb: np.ndarray,
    smoothed: np.ndarray,
    red_core: np.ndarray,
    candidates: list[np.ndarray],
    state: PromptState,
    gt: np.ndarray | None,
    artifacts: str = "all",
) -> dict:
    sample_dir = output_dir / stem
    sample_dir.mkdir(parents=True, exist_ok=True)
    heat_color = cv2.applyColorMap(np.round(smoothed * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    prompt_view = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    x0, y0, x1, y1 = state.box
    cv2.rectangle(prompt_view, (x0, y0), (x1, y1), (0, 255, 255), 2)
    for x, y in state.positive_points:
        cv2.circle(prompt_view, (x, y), 5, (0, 255, 0), -1)
    for x, y in state.negative_points:
        cv2.drawMarker(prompt_view, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 11, 2)
    if artifacts == "all":
        cv2.imwrite(str(sample_dir / "heatmap.png"), heat_color)
        cv2.imwrite(str(sample_dir / "red_core.png"), red_core.astype(np.uint8) * 255)
        cv2.imwrite(str(sample_dir / "prompts.png"), prompt_view)

    ious = []
    for index, mask in enumerate(candidates):
        cv2.imwrite(str(sample_dir / f"M{index}.png"), mask.astype(np.uint8) * 255)
        if gt is not None:
            ious.append(intersection_over_union(mask, gt))

    if candidates and artifacts == "all":
        def panel(array: np.ndarray, title: str) -> np.ndarray:
            view = array.copy()
            cv2.putText(view, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            return view

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        gt_view = np.zeros_like(image_bgr)
        if gt is not None:
            gt_view[gt] = (255, 255, 255)
        top = np.concatenate(
            (
                panel(image_bgr, "SEM"),
                panel(heat_color, "heatmap"),
                panel(prompt_view, "prompts"),
                panel(gt_view, "GT"),
            ),
            axis=1,
        )
        mask_views = []
        for index, mask in enumerate(candidates):
            view = np.zeros_like(image_bgr)
            view[mask] = (255, 255, 255)
            title = f"M{index}" if gt is None else f"M{index} IoU={ious[index]:.3f}"
            mask_views.append(panel(view, title))
        bottom = np.concatenate(mask_views, axis=1)
        cv2.imwrite(str(sample_dir / "candidates.jpg"), np.concatenate((top, bottom), axis=0))
    metadata = asdict(state)
    if ious:
        metadata["candidate_iou"] = ious
        metadata["oracle_best_step"] = int(np.argmax(ious))
        metadata["oracle_best_iou"] = float(max(ious))
    return metadata


def build_report(
    config: FeedbackConfig,
    model_type: str | None,
    prompt_only: bool,
    samples: list[dict],
    total_heatmaps: int,
) -> dict:
    report = {
        "config": asdict(config),
        "model_type": model_type,
        "prompt_only": prompt_only,
        "total_heatmaps": total_heatmaps,
        "completed_samples": len(samples),
        "samples": samples,
    }
    if not samples:
        return report
    report.update(
        {
            "mean_seed_inside_gt": float(np.mean([sample["seed_inside_gt"] for sample in samples])),
            "mean_gt_covered_by_box": float(
                np.mean([sample["gt_covered_by_box"] for sample in samples])
            ),
            "mean_box_precision": float(np.mean([sample["box_precision"] for sample in samples])),
            "total_inference_seconds": float(
                sum(sample.get("elapsed_seconds", 0.0) for sample in samples)
            ),
        }
    )
    if all("oracle_best_iou" in sample for sample in samples):
        report["mean_candidate_iou"] = [
            float(np.mean([sample["candidate_iou"][step] for sample in samples]))
            for step in range(config.feedback_steps + 1)
        ]
        report["mean_oracle_best_iou"] = float(
            np.mean([sample["oracle_best_iou"] for sample in samples])
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--heatmap-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-type", choices=("vit_b", "vit_l", "vit_h"), default="vit_b")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("sam_feedback/output"))
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Skip samples with complete metadata/output.")
    parser.add_argument("--artifacts", choices=("all", "masks"), default="all")
    parser.add_argument("--report-every", type=int, default=25)
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="Generate and evaluate red-core prompts without loading SAM.",
    )
    parser.add_argument("--smooth-radius", type=int, default=0)
    parser.add_argument("--red-core-high-percentile", type=float, default=99.5)
    parser.add_argument("--red-core-low-percentile", type=float, default=99.0)
    parser.add_argument("--box-margin", type=int, default=8)
    parser.add_argument("--feedback-high-percentile", type=float, default=80.0)
    parser.add_argument("--feedback-low-percentile", type=float, default=20.0)
    parser.add_argument("--under-threshold", type=float, default=0.15)
    parser.add_argument("--over-threshold", type=float, default=0.15)
    parser.add_argument("--decision-margin", type=float, default=0.05)
    parser.add_argument("--morphology-radius", type=int, default=5)
    args = parser.parse_args()

    config = FeedbackConfig(
        smooth_radius=args.smooth_radius,
        red_core_high_percentile=args.red_core_high_percentile,
        red_core_low_percentile=args.red_core_low_percentile,
        box_margin=args.box_margin,
        feedback_high_percentile=args.feedback_high_percentile,
        feedback_low_percentile=args.feedback_low_percentile,
        under_threshold=args.under_threshold,
        over_threshold=args.over_threshold,
        decision_margin=args.decision_margin,
        morphology_radius=args.morphology_radius,
    )
    with (args.data_root / "carinthia-s.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["filename"]: row for row in csv.DictReader(handle, delimiter=";")}
    heatmap_paths = sorted(args.heatmap_dir.glob("*.npy"))
    if args.max_images > 0:
        heatmap_paths = heatmap_paths[: args.max_images]
    if not heatmap_paths:
        raise FileNotFoundError(f"No .npy heatmaps found in {args.heatmap_dir}")

    if not args.prompt_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --prompt-only is used")
    predictor = None
    if not args.prompt_only:
        predictor = load_sam_predictor(args.checkpoint, args.model_type, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    report_path = args.output_dir / "report.json"
    run_signature = {
        "config": asdict(config),
        "model_type": None if args.prompt_only else args.model_type,
        "prompt_only": args.prompt_only,
    }
    for index, heatmap_path in enumerate(heatmap_paths, start=1):
        stem = heatmap_path.stem
        if stem not in rows:
            print(f"skip unknown heatmap: {heatmap_path.name}")
            continue
        row = rows[stem]
        sample_dir = args.output_dir / stem
        metadata_path = sample_dir / "metadata.json"
        completion_path = metadata_path if args.prompt_only else sample_dir / "M3.png"
        if args.resume and metadata_path.exists() and completion_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("run_signature") == run_signature:
                samples.append(metadata)
                print(f"[{index}/{len(heatmap_paths)}] resume: {stem}")
                continue
            print(f"[{index}/{len(heatmap_paths)}] stale result, rerunning: {stem}")
        started_at = time.perf_counter()
        image_rgb = load_sem_rgb(args.data_root / row["image_path"])
        heatmap = np.load(heatmap_path).astype(np.float32)
        with Image.open(args.data_root / row["mask_path"]) as mask_image:
            gt = np.asarray(mask_image.convert("L"), dtype=np.uint8) > 127
        if args.prompt_only:
            smoothed = smooth_heatmap(normalize_heatmap(heatmap), config.smooth_radius)
            box, seed_xy, red_core = generate_red_core_prompt(smoothed, config)
            state = PromptState(
                box=np.round(box).astype(int).tolist(),
                positive_points=[list(seed_xy)],
                negative_points=[],
                decisions=[],
            )
            candidates = []
        else:
            candidates, state, smoothed, red_core = iterative_prompt_feedback(
                predictor, image_rgb, heatmap, config
            )
        metadata = save_sample(
            args.output_dir,
            stem,
            image_rgb,
            smoothed,
            red_core,
            candidates,
            state,
            gt,
            artifacts=args.artifacts,
        )
        box_mask = _box_mask(gt.shape, np.asarray(state.box))
        seed_x, seed_y = state.positive_points[0]
        metadata.update(
            {
                "seed_inside_gt": bool(gt[seed_y, seed_x]),
                "gt_covered_by_box": float(np.logical_and(gt, box_mask).sum() / max(gt.sum(), 1)),
                "box_precision": float(np.logical_and(gt, box_mask).sum() / max(box_mask.sum(), 1)),
            }
        )
        metadata.update(
            {
                "filename": stem,
                "label": int(row["label"]),
                "elapsed_seconds": float(time.perf_counter() - started_at),
                "run_signature": run_signature,
            }
        )
        write_json_atomic(metadata_path, metadata)
        samples.append(metadata)
        print(
            f"[{index}/{len(heatmap_paths)}] {stem}: {metadata['elapsed_seconds']:.2f}s, "
            f"feedback={[x['type'] for x in state.decisions]}"
        )
        if args.report_every > 0 and len(samples) % args.report_every == 0:
            partial_report = build_report(
                config,
                None if args.prompt_only else args.model_type,
                args.prompt_only,
                samples,
                len(heatmap_paths),
            )
            write_json_atomic(report_path, partial_report)

    report = build_report(
        config,
        None if args.prompt_only else args.model_type,
        args.prompt_only,
        samples,
        len(heatmap_paths),
    )
    write_json_atomic(report_path, report)
    print(f"saved SAM candidates to: {args.output_dir}")


if __name__ == "__main__":
    main()
