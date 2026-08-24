"""Cache calibration-only candidates and measure their oracle headroom.

This command never reads defect-test ground truth.  Ground truth from the fixed
defect-calibration split is used only to report diagnostic oracle performance.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .pipeline import (
    AdaptiveConfig,
    DensePromptConfig,
    ShapeRouterConfig,
    adaptive_mask,
    calibration_objective,
    dense_heatmap_logits,
    difference_heatmap,
    dominant_component_geometry,
    load_gray,
    mask_metrics,
    normalized_edge_map,
    write_json_atomic,
)
from .run_experiment import _limited_rows, load_sam


CANDIDATE_NAMES = ("dense_only", "component_box", "adaptive")


def _predict_dense(
    predictor,
    score: np.ndarray,
    config: DensePromptConfig,
    box: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    if not np.any(score >= config.threshold) or (box is not None and not len(box)):
        return np.zeros(score.shape, dtype=bool), float("nan")
    masks, qualities, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box,
        mask_input=dense_heatmap_logits(score, config),
        multimask_output=False,
        return_logits=False,
    )
    quality = float(np.asarray(qualities).reshape(-1)[0])
    return np.asarray(masks[0], dtype=bool), quality


def _candidate_features(
    candidate: np.ndarray,
    score: np.ndarray,
    adaptive: AdaptiveConfig,
    edge: np.ndarray,
) -> dict[str, float]:
    high = score >= adaptive.high_threshold
    low_threshold = adaptive.high_threshold * adaptive.low_high_ratio
    low = score < low_threshold
    mass = np.maximum(score - low_threshold, 0.0)
    boundary = cv2.morphologyEx(
        candidate.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
    ).astype(bool)
    area = int(candidate.sum())
    return {
        "area_fraction": float(candidate.mean()),
        "core_coverage": float(np.logical_and(candidate, high).sum() / max(int(high.sum()), 1)),
        "mass_coverage": float(mass[candidate].sum() / max(float(mass.sum()), 1e-8)),
        "low_contamination": float(np.logical_and(candidate, low).sum() / max(area, 1)),
        "edge_alignment": float(edge[boundary].mean()) if boundary.any() else 0.0,
    }


def generate_candidates(
    record: dict,
    predictor,
    dense: DensePromptConfig,
    router: ShapeRouterConfig,
    adaptive: AdaptiveConfig,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Generate all candidates from one shared SAM image embedding."""
    image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
    predictor.set_image(image_rgb)
    box, geometry = dominant_component_geometry(record["score"], dense, router)
    dense_mask, dense_quality = _predict_dense(predictor, record["score"], dense, None)
    if box is None:
        box_mask, box_quality = np.zeros(record["score"].shape, dtype=bool), float("nan")
    else:
        box_mask, box_quality = _predict_dense(predictor, record["score"], dense, box)
    candidates = {
        "dense_only": dense_mask,
        "component_box": box_mask,
        "adaptive": adaptive_mask(record["score"], adaptive),
    }
    edge = normalized_edge_map(image_rgb)
    metadata: dict[str, float] = {
        **{f"geometry_{key}": value for key, value in geometry.items()},
        "dense_only_sam_predicted_iou": dense_quality,
        "component_box_sam_predicted_iou": box_quality,
    }
    for name, candidate in candidates.items():
        metadata.update({
            f"{name}_{key}": value
            for key, value in _candidate_features(candidate, record["score"], adaptive, edge).items()
        })
    for left_index, left in enumerate(CANDIDATE_NAMES):
        for right in CANDIDATE_NAMES[left_index + 1 :]:
            intersection = int(np.logical_and(candidates[left], candidates[right]).sum())
            union = int(np.logical_or(candidates[left], candidates[right]).sum())
            metadata[f"mask_iou_{left}_vs_{right}"] = float(intersection / max(union, 1))
    return candidates, metadata


def _config_json(
    dense: DensePromptConfig, router: ShapeRouterConfig, adaptive: AdaptiveConfig
) -> str:
    return json.dumps(
        {"dense": asdict(dense), "router": asdict(router), "adaptive": asdict(adaptive)},
        sort_keys=True,
    )


def _save_cache(
    path: Path,
    filename: str,
    config_json: str,
    candidates: dict[str, np.ndarray],
    metadata: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(
        temporary,
        filename=np.asarray(filename),
        config_json=np.asarray(config_json),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        **{name: mask.astype(np.uint8) for name, mask in candidates.items()},
    )
    temporary.replace(path)


def _load_cache(path: Path, filename: str, config_json: str):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as cached:
            if str(cached["filename"]) != filename or str(cached["config_json"]) != config_json:
                return None
            candidates = {name: cached[name].astype(bool) for name in CANDIDATE_NAMES}
            metadata = json.loads(str(cached["metadata_json"]))
        return candidates, metadata
    except (KeyError, ValueError, OSError, json.JSONDecodeError):
        return None


def _summary(metrics: list[dict]) -> dict:
    by_label = {}
    for label in range(1, 6):
        group = [item for item in metrics if int(item["label"]) == label]
        if group:
            by_label[str(label)] = {
                "count": len(group),
                "mean_dice": float(np.mean([item["dice"] for item in group])),
                "mean_iou": float(np.mean([item["iou"] for item in group])),
            }
    return {
        "count": len(metrics),
        "objective": calibration_objective(metrics),
        "mean_dice": float(np.mean([item["dice"] for item in metrics])),
        "mean_iou": float(np.mean([item["iou"] for item in metrics])),
        "mean_precision": float(np.mean([item["precision"] for item in metrics])),
        "mean_recall": float(np.mean([item["recall"] for item in metrics])),
        "label_macro_iou": float(np.mean([value["mean_iou"] for value in by_label.values()])),
        "by_label": by_label,
    }


def analyze_records(
    records: list[dict],
    predictor,
    output_dir: Path,
    dense: DensePromptConfig,
    router: ShapeRouterConfig,
    adaptive: AdaptiveConfig,
) -> dict:
    cache_dir = output_dir / "candidate_cache"
    config_json = _config_json(dense, router, adaptive)
    per_candidate: dict[str, list[dict]] = defaultdict(list)
    oracle_metrics = []
    csv_rows = []
    wins = Counter()
    wins_by_label: dict[int, Counter] = defaultdict(Counter)

    for index, record in enumerate(records, start=1):
        filename = record["row"]["filename"]
        if Path(filename).name != filename:
            raise ValueError(f"Expected basename filename, got: {filename}")
        cache_path = cache_dir / f"{filename}.npz"
        cached = _load_cache(cache_path, filename, config_json)
        cache_hit = cached is not None
        if cached is None:
            candidates, metadata = generate_candidates(record, predictor, dense, router, adaptive)
            _save_cache(cache_path, filename, config_json, candidates, metadata)
        else:
            candidates, metadata = cached

        label = int(record["row"]["label"])
        metrics_by_name = {}
        for name in CANDIDATE_NAMES:
            values = mask_metrics(candidates[name], record["target"])
            values.update(filename=filename, label=label)
            metrics_by_name[name] = values
            per_candidate[name].append(values)
        winner = max(CANDIDATE_NAMES, key=lambda name: metrics_by_name[name]["iou"])
        oracle_values = dict(metrics_by_name[winner])
        oracle_values["selected_candidate"] = winner
        oracle_metrics.append(oracle_values)
        wins[winner] += 1
        wins_by_label[label][winner] += 1
        row = {
            "filename": filename,
            "label": label,
            "role": record["row"]["role"],
            "cache_hit": cache_hit,
            "oracle_candidate": winner,
            **metadata,
        }
        for name, values in metrics_by_name.items():
            row.update({f"{name}_{key}": values[key] for key in ("dice", "iou", "precision", "recall")})
        csv_rows.append(row)
        print(f"candidate oracle [{index}/{len(records)}] {filename} ({'cache' if cache_hit else 'generated'})")

    fieldnames = sorted({key for row in csv_rows for key in row})
    with (output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    candidate_summaries = {name: _summary(per_candidate[name]) for name in CANDIDATE_NAMES}
    best_single = max(CANDIDATE_NAMES, key=lambda name: candidate_summaries[name]["objective"])
    oracle_summary = _summary(oracle_metrics)
    report = {
        "schema_version": 1,
        "scope": "defect_calibration_only",
        "ground_truth_usage": "diagnostic candidate metrics and oracle only; never candidate generation",
        "sample_count": len(records),
        "configs": json.loads(config_json),
        "candidates": candidate_summaries,
        "best_single_candidate": best_single,
        "oracle": {
            **oracle_summary,
            "wins": {name: int(wins[name]) for name in CANDIDATE_NAMES},
            "wins_by_label": {
                str(label): {name: int(counter[name]) for name in CANDIDATE_NAMES}
                for label, counter in sorted(wins_by_label.items())
            },
            "objective_headroom_over_best_single": float(
                oracle_summary["objective"] - candidate_summaries[best_single]["objective"]
            ),
            "mean_iou_headroom_over_best_single": float(
                oracle_summary["mean_iou"] - candidate_summaries[best_single]["mean_iou"]
            ),
        },
        "cache": {
            "directory": str(cache_dir),
            "format": "one compressed npz per calibration sample",
        },
    }
    write_json_atomic(output_dir / "oracle_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-calibration", type=int, default=0, help="Smoke limit; 0 uses all 874.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(
        (args.source_experiment_dir / "split_manifest.json").read_text(encoding="utf-8")
    )
    calibration = json.loads(
        (args.source_experiment_dir / "calibration.json").read_text(encoding="utf-8")
    )
    with np.load(args.source_experiment_dir / "normal_reference.npz") as reference:
        template, mad = reference["template"], reference["mad"]
    dense = DensePromptConfig(**calibration["shape_dense_prompt"])
    router = ShapeRouterConfig(**calibration["shape_router"])
    adaptive = AdaptiveConfig(**calibration["adaptive"])
    rows = _limited_rows(manifest, "defect_calibration", args.max_calibration)
    records = []
    for row in rows:
        image = load_gray(args.data_root / row["image_path"])
        records.append({
            "row": row,
            "image": image,
            "target": load_gray(args.data_root / row["mask_path"]) > 127,
            "score": difference_heatmap(image, template, mad),
        })
    predictor = load_sam(args.checkpoint, args.device)
    report = analyze_records(records, predictor, args.output_dir, dense, router, adaptive)
    print(json.dumps({
        "best_single_candidate": report["best_single_candidate"],
        "best_single_mean_iou": report["candidates"][report["best_single_candidate"]]["mean_iou"],
        "oracle_mean_iou": report["oracle"]["mean_iou"],
        "oracle_mean_iou_headroom": report["oracle"]["mean_iou_headroom_over_best_single"],
    }, indent=2))
    print(f"saved report: {args.output_dir / 'oracle_report.json'}")


if __name__ == "__main__":
    main()
