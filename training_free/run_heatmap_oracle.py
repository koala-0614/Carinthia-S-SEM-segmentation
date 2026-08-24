"""Measure the exact per-image global-threshold upper bound of the heatmap."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .pipeline import difference_heatmap, load_gray, write_json_atomic


def best_threshold_iou(score: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Find the best IoU among all masks of the form ``score >= threshold``.

    Equal score values are kept as one group, so the result cannot exploit an
    ordering between pixels that no real threshold can separate.
    """
    values = np.asarray(score, dtype=np.float32).reshape(-1)
    truth = np.asarray(target, dtype=bool).reshape(-1)
    order = np.argsort(-values, kind="stable")
    sorted_values = values[order]
    cumulative_tp = np.cumsum(truth[order], dtype=np.int64)
    group_ends = np.flatnonzero(
        np.r_[sorted_values[:-1] != sorted_values[1:], True]
    )
    predicted_area = group_ends + 1
    tp = cumulative_tp[group_ends]
    target_area = int(truth.sum())
    fp = predicted_area - tp
    ious = tp / np.maximum(target_area + fp, 1)
    best_position = int(np.argmax(ious))
    end = int(group_ends[best_position])
    best_tp = int(tp[best_position])
    best_predicted_area = end + 1
    return {
        "threshold": float(sorted_values[end]),
        "iou": float(ious[best_position]),
        "dice": float(2 * best_tp / max(best_predicted_area + target_area, 1)),
        "precision": float(best_tp / max(best_predicted_area, 1)),
        "recall": float(best_tp / max(target_area, 1)),
        "predicted_fraction": float(best_predicted_area / len(values)),
    }


def _summary(rows: list[dict]) -> dict:
    by_label = {}
    for label in range(1, 6):
        group = [row for row in rows if int(row["label"]) == label]
        if group:
            by_label[str(label)] = {
                "count": len(group),
                "mean_iou": float(np.mean([row["heatmap_oracle_iou"] for row in group])),
                "mean_dice": float(np.mean([row["heatmap_oracle_dice"] for row in group])),
                "mean_threshold": float(np.mean([row["heatmap_oracle_threshold"] for row in group])),
            }
    return {
        "count": len(rows),
        "mean_iou": float(np.mean([row["heatmap_oracle_iou"] for row in rows])),
        "median_iou": float(np.median([row["heatmap_oracle_iou"] for row in rows])),
        "mean_dice": float(np.mean([row["heatmap_oracle_dice"] for row in rows])),
        "mean_precision": float(np.mean([row["heatmap_oracle_precision"] for row in rows])),
        "mean_recall": float(np.mean([row["heatmap_oracle_recall"] for row in rows])),
        "label_macro_iou": float(np.mean([item["mean_iou"] for item in by_label.values()])),
        "by_label": by_label,
    }


def analyze_heatmap_oracle(
    data_root: Path,
    rows: list[dict],
    template: np.ndarray,
    mad: np.ndarray,
    comparison: dict[str, dict],
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for index, row in enumerate(rows, start=1):
        image = load_gray(data_root / row["image_path"])
        target = load_gray(data_root / row["mask_path"]) > 127
        oracle = best_threshold_iou(difference_heatmap(image, template, mad), target)
        item = {
            "filename": row["filename"],
            "label": int(row["label"]),
            "role": row["role"],
            **{f"heatmap_oracle_{key}": value for key, value in oracle.items()},
        }
        if row["filename"] in comparison:
            baseline = comparison[row["filename"]]
            item["current_method_iou"] = float(baseline["iou"])
            item["current_method_dice"] = float(baseline["dice"])
            item["oracle_minus_current_iou"] = (
                item["heatmap_oracle_iou"] - item["current_method_iou"]
            )
        results.append(item)
        print(f"heatmap oracle [{index}/{len(rows)}] {row['filename']}")

    fieldnames = sorted({key for row in results for key in row})
    with (output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    report = {
        "schema_version": 1,
        "definition": "per-image exact best IoU over every realizable mask score >= threshold",
        "ground_truth_usage": "diagnostic oracle only; threshold is independently selected with GT per image",
        "role": rows[0]["role"] if rows else None,
        "heatmap_oracle": _summary(results),
    }
    paired = [row for row in results if "current_method_iou" in row]
    if paired:
        differences = np.asarray([row["oracle_minus_current_iou"] for row in paired])
        current_ious = np.asarray([row["current_method_iou"] for row in paired])
        heatmap_ious = np.asarray([row["heatmap_oracle_iou"] for row in paired])
        hybrid_ious = np.maximum(current_ious, heatmap_ious)
        report["comparison_to_current_method"] = {
            "method": "shape_routed_sam",
            "paired_count": len(paired),
            "current_mean_iou": float(current_ious.mean()),
            "heatmap_oracle_mean_iou": float(heatmap_ious.mean()),
            "mean_iou_difference": float(differences.mean()),
            "median_iou_difference": float(np.median(differences)),
            "heatmap_oracle_better_fraction": float(np.mean(differences > 0)),
            "current_method_better_fraction": float(np.mean(differences < 0)),
            "tie_fraction": float(np.mean(differences == 0)),
            "hybrid_selection_oracle": {
                "definition": "per-image max(current method IoU, heatmap threshold oracle IoU)",
                "mean_iou": float(hybrid_ious.mean()),
                "mean_iou_headroom_over_current": float(hybrid_ious.mean() - current_ious.mean()),
            },
            "by_label": {
                str(label): {
                    "count": len(group),
                    "current_mean_iou": float(np.mean([row["current_method_iou"] for row in group])),
                    "heatmap_oracle_mean_iou": float(np.mean([row["heatmap_oracle_iou"] for row in group])),
                    "mean_iou_difference": float(np.mean([row["oracle_minus_current_iou"] for row in group])),
                    "hybrid_oracle_mean_iou": float(np.mean([
                        max(row["heatmap_oracle_iou"], row["current_method_iou"])
                        for row in group
                    ])),
                }
                for label in range(1, 6)
                if (group := [row for row in paired if int(row["label"]) == label])
            },
        }
    write_json_atomic(output_dir / "report.json", report)
    return report


def _comparison_rows(path: Path, role: str) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        return {
            row["filename"]: row
            for row in rows
            if row.get("method") == "shape_routed_sam" and row.get("role") == role
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--role", choices=("defect_calibration", "defect_test"), default="defect_test")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--comparison-csv", type=Path)
    args = parser.parse_args()

    manifest = json.loads(
        (args.source_experiment_dir / "split_manifest.json").read_text(encoding="utf-8")
    )
    rows = [row for row in manifest["samples"] if row["role"] == args.role]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    with np.load(args.source_experiment_dir / "normal_reference.npz") as reference:
        template, mad = reference["template"], reference["mad"]
    comparison_path = args.comparison_csv or args.source_experiment_dir / "per_sample.csv"
    report = analyze_heatmap_oracle(
        args.data_root,
        rows,
        template,
        mad,
        _comparison_rows(comparison_path, args.role),
        args.output_dir,
    )
    print(json.dumps(report, indent=2))
    print(f"saved report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
