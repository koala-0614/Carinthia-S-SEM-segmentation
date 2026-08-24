"""Evaluate the calibration-selected always-tight-component-box policy on test."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .pipeline import (
    DensePromptConfig,
    ShapeRouterConfig,
    dense_heatmap_logits,
    difference_heatmap,
    dominant_component_geometry,
    load_gray,
    mask_metrics,
    write_json_atomic,
)
from .run_experiment import (
    _bootstrap_improvement,
    _limited_rows,
    _summarize_defects,
    _summarize_normals,
    load_sam,
)


METHOD = "tight_component_box_sam"


def predict_tight_component_box(record, predictor, dense, router):
    """Use one dominant-component box plus dense logits, with no points."""
    empty_features = {
        "fill_ratio": 0.0,
        "elongation": 0.0,
        "box_fraction": 0.0,
        "dominance": 0.0,
        "sam_predicted_iou": None,
    }
    if not np.any(record["score"] >= dense.threshold):
        return np.zeros(record["score"].shape, dtype=bool), empty_features
    box, features = dominant_component_geometry(record["score"], dense, router)
    if box is None:
        return np.zeros(record["score"].shape, dtype=bool), empty_features
    predictor.set_image(cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB))
    masks, qualities, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box,
        mask_input=dense_heatmap_logits(record["score"], dense),
        multimask_output=False,
        return_logits=False,
    )
    return np.asarray(masks[0], dtype=bool), {
        **features,
        "sam_predicted_iou": float(np.asarray(qualities).reshape(-1)[0]),
    }


def _current_results(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["filename"]: row
            for row in csv.DictReader(handle)
            if row.get("method") == "shape_routed_sam" and row.get("role") == "defect_test"
        }


def evaluate(args) -> dict:
    source = args.source_experiment_dir
    manifest = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
    calibration = json.loads((source / "calibration.json").read_text(encoding="utf-8"))
    with np.load(source / "normal_reference.npz") as reference:
        template, mad = reference["template"], reference["mad"]
    dense = DensePromptConfig(**calibration["shape_dense_prompt"])
    router = ShapeRouterConfig(**calibration["shape_router"])
    rows = (
        _limited_rows(manifest, "defect_test", args.max_test)
        + _limited_rows(manifest, "normal_test", args.max_test)
    )
    current = _current_results(source / "per_sample.csv")
    predictor = load_sam(args.checkpoint, args.device)
    samples = []
    csv_rows = []
    mask_dir = args.output_dir / METHOD / "masks"
    if not args.no_save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=1):
        image = load_gray(args.data_root / row["image_path"])
        target = load_gray(args.data_root / row["mask_path"]) > 127
        record = {
            "image": image,
            "target": target,
            "score": difference_heatmap(image, template, mad),
            "row": row,
        }
        prediction, metadata = predict_tight_component_box(
            record, predictor, dense, router
        )
        item = {
            "filename": row["filename"],
            "label": int(row["label"]),
            "role": row["role"],
            "target_fraction": float(target.mean()),
            **mask_metrics(prediction, target),
            **metadata,
        }
        if row["filename"] in current:
            item["shape_routed_iou"] = float(current[row["filename"]]["iou"])
            item["iou_difference"] = item["iou"] - item["shape_routed_iou"]
        samples.append(item)
        csv_rows.append({"method": METHOD, **item})
        if not args.no_save_masks:
            cv2.imwrite(str(mask_dir / f"{row['filename']}.png"), prediction.astype(np.uint8) * 255)
        print(f"tight component-box test [{index}/{len(rows)}] {row['filename']}")

    fields = sorted({key for row in csv_rows for key in row})
    with (args.output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    defects = [item for item in samples if item["label"] != 6]
    normals = [item for item in samples if item["label"] == 6]
    paired = [item for item in defects if "shape_routed_iou" in item]
    report = {
        "schema_version": 1,
        "method": METHOD,
        "selection": "always tight component-box selected from calibration-only candidate analysis",
        "configs": {"dense": calibration["shape_dense_prompt"], "geometry": calibration["shape_router"]},
        "limited_test_samples_per_role": args.max_test,
        "defects": _summarize_defects(defects),
        "normals": _summarize_normals(normals),
    }
    if paired:
        report["paired_iou_difference_over_shape_routed_sam"] = _bootstrap_improvement(
            np.asarray([item["iou"] for item in paired]),
            np.asarray([item["shape_routed_iou"] for item in paired]),
        )
    write_json_atomic(args.output_dir / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--source-experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-test", type=int, default=0, help="Smoke limit per role; 0 uses all.")
    parser.add_argument("--no-save-masks", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate(args)
    print(json.dumps({
        "mean_iou": report["defects"].get("mean_iou"),
        "shape_routed_difference": report.get("paired_iou_difference_over_shape_routed_sam"),
    }, indent=2))
    print(f"saved report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
