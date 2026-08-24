"""Calibrate Stage-2 residual gates and evaluate only a frozen retained gate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .cpu_selector import deterministic_label_folds, passes_retention, summarize_calibration
from .pipeline import AdaptiveConfig, difference_heatmap, load_gray, mask_metrics, write_json_atomic
from .residual_completion import RESIDUAL_GATES, complete_with_residuals, gate_to_dict
from .run_cpu_selector import _csv_index, _load_calibration_cache, _write_csv
from .run_experiment import _bootstrap_improvement, _legacy_baseline, _summarize_defects, _summarize_normals


METHOD = "selective_residual_completion"


def _summary_rows(predictions, targets, labels, filenames):
    rows = []
    for prediction, target, label, filename in zip(predictions, targets, labels, filenames):
        rows.append({"filename": filename, "label": int(label), **mask_metrics(prediction, target)})
    return rows


def run(args) -> dict:
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    source = args.source_experiment_dir
    manifest = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
    calibration = json.loads((source / "calibration.json").read_text(encoding="utf-8"))
    adaptive_config = AdaptiveConfig(**calibration["adaptive"])
    with np.load(source / "normal_reference.npz") as reference:
        template, mad = reference["template"], reference["mad"]
    rows_by_name = {row["filename"]: row for row in manifest["samples"]}
    oracle_rows = _csv_index(args.candidate_dir / "per_sample.csv")
    names = sorted(name for name, row in oracle_rows.items() if row["role"] == "defect_calibration")
    labels = np.asarray([int(oracle_rows[name]["label"]) for name in names])
    folds = deterministic_label_folds(labels, folds=5, seed=args.seed)
    tight_masks, adaptive_masks, scores, targets = [], [], [], []
    for name in names:
        row = rows_by_name[name]
        image = load_gray(args.data_root / row["image_path"])
        scores.append(difference_heatmap(image, template, mad))
        tight, adaptive, _ = _load_calibration_cache(args.candidate_dir, name)
        tight_masks.append(tight)
        adaptive_masks.append(adaptive)
        targets.append(load_gray(args.data_root / row["mask_path"]) > 127)
    baseline_rows = _summary_rows(tight_masks, targets, labels, names)
    baseline = summarize_calibration(baseline_rows)
    trials = []
    calibration_predictions = {}
    for gate in RESIDUAL_GATES:
        predictions, metadata = [], []
        for tight, adaptive, score in zip(tight_masks, adaptive_masks, scores):
            prediction, values = complete_with_residuals(
                tight, adaptive, score, gate,
                adaptive_config.high_threshold,
                adaptive_config.high_threshold * adaptive_config.low_high_ratio,
            )
            predictions.append(prediction)
            metadata.append(values)
        calibration_predictions[gate.name] = predictions
        metric_rows = _summary_rows(predictions, targets, labels, names)
        summary = summarize_calibration(metric_rows)
        fold_mean_improvements = [
            float(np.mean([metric_rows[i]["iou"] - baseline_rows[i]["iou"] for i in range(len(names)) if folds[i] == fold]))
            for fold in range(5)
        ]
        switch_fraction = float(np.mean([item["added_fraction"] > 0 for item in metadata]))
        retained = passes_retention(summary, baseline) and all(value > 0 for value in fold_mean_improvements)
        trials.append({
            "gate": gate_to_dict(gate),
            "sample_addition_fraction": switch_fraction,
            "mean_added_fraction": float(np.mean([item["added_fraction"] for item in metadata])),
            "fold_mean_iou_improvements": fold_mean_improvements,
            "retained": retained,
            "summary": summary,
        })
    retained = [trial for trial in trials if trial["retained"]]
    winner = max(retained, key=lambda item: (item["summary"]["objective"], item["summary"]["mean_iou"], -item["sample_addition_fraction"])) if retained else None

    stage1_report = json.loads((args.stage1_dir / "calibration_cv_report.json").read_text(encoding="utf-8"))
    stage1_summary = stage1_report["selected"]["summary"] if stage1_report.get("selected") else None
    comparison = None
    if winner and stage1_summary:
        winner_predictions = calibration_predictions[winner["gate"]["name"]]
        with (args.stage1_dir / "calibration_oof.csv").open(newline="", encoding="utf-8") as handle:
            stage1_oof = {row["filename"]: row for row in csv.DictReader(handle)}
        policy = json.loads((args.stage1_dir / "frozen_policy.json").read_text(encoding="utf-8"))
        score_key = f"{policy['model_name']}_oof_score"
        stage1_masks = [adaptive_masks[i] if float(stage1_oof[name][score_key]) > policy["margin"] else tight_masks[i] for i, name in enumerate(names)]
        stage1_rows = _summary_rows(stage1_masks, targets, labels, names)
        residual_rows = _summary_rows(winner_predictions, targets, labels, names)
        oracle_rows_pair = [stage1_rows[i] if stage1_rows[i]["iou"] >= residual_rows[i]["iou"] else residual_rows[i] for i in range(len(names))]
        comparison = {
            "stage1_oof": summarize_calibration(stage1_rows),
            "stage2": summarize_calibration(residual_rows),
            "paired_oracle": summarize_calibration(oracle_rows_pair),
        }
        comparison["oracle_mean_iou_headroom_over_better"] = float(
            comparison["paired_oracle"]["mean_iou"] - max(comparison["stage1_oof"]["mean_iou"], comparison["stage2"]["mean_iou"])
        )
    calibration_report = {
        "schema_version": 1,
        "scope": "fixed defect_calibration only",
        "gate_grid_predeclared": [gate_to_dict(gate) for gate in RESIDUAL_GATES],
        "retention": "improve objective and mean IoU, reliable labels within -0.02, positive mean IoU gain in every fold",
        "baseline": baseline,
        "trials": trials,
        "selected": winner,
        "stage1_comparison": comparison,
    }
    write_json_atomic(output / "calibration_report.json", calibration_report)
    if not winner:
        report = {"schema_version": 1, "method": METHOD, "retained": False, "stop_reason": "No residual gate improved mean IoU in every calibration fold while satisfying retention constraints", "calibration": calibration_report}
        write_json_atomic(output / "report.json", report)
        return report

    selected_gate = next(gate for gate in RESIDUAL_GATES if gate.name == winner["gate"]["name"])
    frozen = {"schema_version": 1, "gate": gate_to_dict(selected_gate), "seed": args.seed, "retained": True}
    write_json_atomic(output / "frozen_gate.json", frozen)
    # Gate is frozen above. Test GT is loaded only after each prediction is finalized.
    tight_rows = _csv_index(args.tight_test_dir / "per_sample.csv", "tight_component_box_sam")
    adaptive_rows = _csv_index(args.adaptive_test_dir / "per_sample.csv", "adaptive")
    test_names = sorted(set(tight_rows) & set(adaptive_rows))
    mask_dir = output / METHOD / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    samples, routing = [], []
    for name in test_names:
        row = rows_by_name[name]
        image = load_gray(args.data_root / row["image_path"])
        score = difference_heatmap(image, template, mad)
        tight = load_gray(args.tight_test_dir / "tight_component_box_sam" / "masks" / f"{name}.png") > 127
        adaptive = load_gray(args.adaptive_test_dir / "adaptive" / "masks" / f"{name}.png") > 127
        prediction, metadata = complete_with_residuals(
            tight, adaptive, score, selected_gate,
            adaptive_config.high_threshold,
            adaptive_config.high_threshold * adaptive_config.low_high_ratio,
        )
        cv2.imwrite(str(mask_dir / f"{name}.png"), prediction.astype(np.uint8) * 255)
        target = load_gray(args.data_root / row["mask_path"]) > 127
        item = {
            "filename": name, "label": int(row["label"]), "role": row["role"],
            "target_fraction": float(target.mean()),
            **mask_metrics(prediction, target), **metadata,
            "tight_component_box_iou": float(tight_rows[name]["iou"]),
        }
        samples.append(item)
        routing.append({"filename": name, "role": row["role"], **metadata})
    _write_csv(output / "routing_decisions.csv", routing)
    _write_csv(output / "per_sample.csv", [{"method": METHOD, **item} for item in samples])
    defects = [item for item in samples if item["label"] != 6]
    normals = [item for item in samples if item["label"] == 6]
    legacy_summary, legacy_samples = _legacy_baseline(args.legacy_report, {item["filename"] for item in defects})
    common = [item for item in defects if item["filename"] in legacy_samples]
    report = {
        "schema_version": 1, "method": METHOD, "retained": True,
        "gate": gate_to_dict(selected_gate), "calibration_selected": winner,
        "test": {
            "sample_addition_fraction": float(np.mean([item["added_fraction"] > 0 for item in samples])),
            "defects": _summarize_defects(defects), "normals": _summarize_normals(normals),
            "paired_iou_over_tight_component_box": _bootstrap_improvement(
                np.asarray([item["iou"] for item in defects]), np.asarray([item["tight_component_box_iou"] for item in defects]), seed=args.seed
            ),
        },
        "legacy_sam_m0": legacy_summary,
        "paired_iou_over_legacy_m0": _bootstrap_improvement(
            np.asarray([item["iou"] for item in common]), np.asarray([legacy_samples[item["filename"]]["iou"] for item in common]), seed=args.seed
        ),
    }
    write_json_atomic(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--source-experiment-dir", type=Path, default=Path("outputs_shape_routed_sam_v1"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("outputs_candidate_oracle_v1"))
    parser.add_argument("--tight-test-dir", type=Path, default=Path("outputs_component_box_test_v1"))
    parser.add_argument("--adaptive-test-dir", type=Path, default=Path("outputs_training_free_v2"))
    parser.add_argument("--stage1-dir", type=Path, default=Path("outputs_cpu_selector_v1"))
    parser.add_argument("--legacy-report", type=Path, default=Path("outputs_runpod/sam_vit_h_all/report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_residual_completion_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({"retained": report["retained"], "report": str(args.output_dir / "report.json")}, indent=2))


if __name__ == "__main__":
    main()
