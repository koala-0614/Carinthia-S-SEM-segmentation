"""Train Stage-1 on calibration masks, freeze it, then evaluate saved test masks."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cpu_selector import (
    FEATURE_NAMES,
    deterministic_label_folds,
    extract_selector_features,
    oof_predictions,
    passes_retention,
    selected_metrics,
    summarize_calibration,
)
from .pipeline import AdaptiveConfig, DensePromptConfig, ShapeRouterConfig, difference_heatmap, load_gray, write_json_atomic
from .run_experiment import _bootstrap_improvement, _legacy_baseline, _summarize_defects, _summarize_normals


METHOD = "gt_free_tight_adaptive_selector"
MODEL_SPECS = {
    "logistic_positive_gain": {
        "classification": True,
        "margins": (0.5, 0.6, 0.7, 0.8, 0.9),
    },
    "shallow_gradient_boosted_gain": {
        "classification": False,
        "margins": (0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1),
    },
}


def model_factory(name: str, seed: int):
    if name == "logistic_positive_gain":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, random_state=seed),
        )
    if name == "shallow_gradient_boosted_gain":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=100,
                max_depth=2,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=seed,
            ),
        )
    raise KeyError(name)


def _csv_index(path: Path, method: str | None = None) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if method is not None:
        rows = [row for row in rows if row.get("method") == method]
    return {row["filename"]: row for row in rows}


def _float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _metric(row: dict, prefix: str = "") -> dict:
    return {
        "filename": row["filename"],
        "label": int(row["label"]),
        **{key: float(row[f"{prefix}{key}"]) for key in ("iou", "dice", "precision", "recall")},
        "predicted_fraction": float(row.get(f"{prefix}predicted_fraction", row.get("predicted_fraction", 0.0))),
        "target_fraction": float(row.get("target_fraction", 0.0)),
    }


def _load_calibration_cache(path: Path, filename: str):
    with np.load(path / "candidate_cache" / f"{filename}.npz", allow_pickle=False) as cached:
        metadata = json.loads(str(cached["metadata_json"]))
        return cached["component_box"].astype(bool), cached["adaptive"].astype(bool), metadata


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _predict(model, name: str, features: np.ndarray) -> np.ndarray:
    if MODEL_SPECS[name]["classification"]:
        return model.predict_proba(features)[:, 1]
    return model.predict(features)


def run(args) -> dict:
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    source = args.source_experiment_dir
    manifest = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
    calibration = json.loads((source / "calibration.json").read_text(encoding="utf-8"))
    with np.load(source / "normal_reference.npz") as reference:
        template, mad = reference["template"], reference["mad"]
    dense = DensePromptConfig(**calibration["shape_dense_prompt"])
    router = ShapeRouterConfig(**calibration["shape_router"])
    adaptive_config = AdaptiveConfig(**calibration["adaptive"])
    rows_by_name = {row["filename"]: row for row in manifest["samples"]}
    oracle_rows = _csv_index(args.candidate_dir / "per_sample.csv")

    names = sorted(name for name, row in oracle_rows.items() if row["role"] == "defect_calibration")
    labels = np.asarray([int(oracle_rows[name]["label"]) for name in names])
    folds = deterministic_label_folds(labels, folds=5, seed=args.seed)
    feature_rows, base_metrics, adaptive_metrics = [], [], []
    for index, name in enumerate(names):
        row = rows_by_name[name]
        image = load_gray(args.data_root / row["image_path"])
        score = difference_heatmap(image, template, mad)
        tight, adaptive_mask, metadata = _load_calibration_cache(args.candidate_dir, name)
        features = extract_selector_features(
            image, score, tight, adaptive_mask,
            _float(metadata.get("component_box_sam_predicted_iou")),
            dense, router, adaptive_config,
        )
        feature_rows.append({"filename": name, "role": row["role"], "fold": int(folds[index]), **features})
        base_metrics.append(_metric(oracle_rows[name], "component_box_"))
        adaptive_metrics.append(_metric(oracle_rows[name], "adaptive_"))
    _write_csv(output / "calibration_features.csv", feature_rows)
    x = np.asarray([[row[key] for key in FEATURE_NAMES] for row in feature_rows], dtype=float)
    gain = np.asarray([adaptive_metrics[i]["iou"] - base_metrics[i]["iou"] for i in range(len(names))])
    baseline = summarize_calibration(base_metrics)

    trials, oof_by_model = [], {}
    for model_name, spec in MODEL_SPECS.items():
        oof = oof_predictions(
            x, gain, folds, lambda name=model_name: model_factory(name, args.seed), spec["classification"]
        )
        oof_by_model[model_name] = oof
        for margin in spec["margins"]:
            switch = oof > margin
            summary = summarize_calibration(selected_metrics(base_metrics, adaptive_metrics, switch))
            trials.append({
                "model": model_name,
                "margin": margin,
                "switch_fraction": float(switch.mean()),
                "retained": passes_retention(summary, baseline),
                "summary": summary,
            })
    retained = [trial for trial in trials if trial["retained"]]
    winner = max(retained, key=lambda item: (item["summary"]["objective"], item["summary"]["mean_iou"], -item["switch_fraction"])) if retained else None
    chosen_name = winner["model"] if winner else "logistic_positive_gain"
    chosen_margin = float(winner["margin"]) if winner else 1.0
    model = model_factory(chosen_name, args.seed)
    model.fit(x, (gain > 0).astype(int) if MODEL_SPECS[chosen_name]["classification"] else gain)
    temporary_model = output / "selector_model.joblib.tmp"
    joblib.dump(model, temporary_model)
    temporary_model.replace(output / "selector_model.joblib")

    normal_calibration = []
    for row in manifest["samples"]:
        if row["role"] != "normal_calibration":
            continue
        image = load_gray(args.data_root / row["image_path"])
        score = difference_heatmap(image, template, mad)
        normal_calibration.append({"filename": row["filename"], "maximum_score": float(score.max()), "active": bool(np.any(score >= dense.threshold))})
    if any(item["active"] for item in normal_calibration):
        raise RuntimeError("Normal calibration has active tight-box samples but no cached SAM masks")

    policy = {
        "schema_version": 1,
        "stage": "GT-free tight-box versus adaptive selector",
        "seed": args.seed,
        "feature_names": list(FEATURE_NAMES),
        "model_name": chosen_name,
        "margin": chosen_margin,
        "retained": bool(winner),
        "default_candidate": "tight_component_box_sam",
        "switch_candidate": "adaptive",
        "decision": "switch iff frozen model score > margin",
        "folds": {name: int(folds[i]) for i, name in enumerate(names)},
        "normal_calibration": {
            "count": len(normal_calibration),
            "active_at_dense_threshold": sum(item["active"] for item in normal_calibration),
            "maximum_score": max(item["maximum_score"] for item in normal_calibration),
            "false_positive_constraint_satisfied": not any(item["active"] for item in normal_calibration),
        },
    }
    write_json_atomic(output / "frozen_policy.json", policy)
    oof_rows = []
    for i, name in enumerate(names):
        row = {"filename": name, "label": int(labels[i]), "fold": int(folds[i]), "adaptive_iou_gain": float(gain[i])}
        for model_name, values in oof_by_model.items():
            row[f"{model_name}_oof_score"] = float(values[i])
        oof_rows.append(row)
    _write_csv(output / "calibration_oof.csv", oof_rows)
    cv_report = {
        "schema_version": 1,
        "scope": "fixed defect_calibration only",
        "feature_ground_truth_free": True,
        "fold_count": 5,
        "baseline": baseline,
        "trials": trials,
        "selected": winner,
        "retained": bool(winner),
        "normal_calibration": policy["normal_calibration"],
    }
    write_json_atomic(output / "calibration_cv_report.json", cv_report)
    if not winner:
        report = {"schema_version": 1, "method": METHOD, "retained": False, "stop_reason": "No OOF policy passed Stage-1 retention constraints", "calibration": cv_report}
        write_json_atomic(output / "report.json", report)
        return report

    # The policy and model are now serialized and frozen; only now touch test features.
    tight_rows = _csv_index(args.tight_test_dir / "per_sample.csv", "tight_component_box_sam")
    adaptive_rows = _csv_index(args.adaptive_test_dir / "per_sample.csv", "adaptive")
    test_names = sorted(set(tight_rows) & set(adaptive_rows))
    test_feature_rows, test_masks = [], []
    for name in test_names:
        row = rows_by_name[name]
        image = load_gray(args.data_root / row["image_path"])
        score = difference_heatmap(image, template, mad)
        tight_path = args.tight_test_dir / "tight_component_box_sam" / "masks" / f"{name}.png"
        adaptive_path = args.adaptive_test_dir / "adaptive" / "masks" / f"{name}.png"
        tight_mask = load_gray(tight_path) > 127
        adaptive_mask = load_gray(adaptive_path) > 127
        features = extract_selector_features(
            image, score, tight_mask, adaptive_mask,
            _float(tight_rows[name].get("sam_predicted_iou")), dense, router, adaptive_config,
        )
        test_feature_rows.append({"filename": name, "role": row["role"], **features})
        test_masks.append((tight_path, adaptive_path))
    _write_csv(output / "test_features.csv", test_feature_rows)
    test_x = np.asarray([[row[key] for key in FEATURE_NAMES] for row in test_feature_rows], dtype=float)
    scores = _predict(model, chosen_name, test_x)
    switches = scores > chosen_margin
    mask_output = output / METHOD / "masks"
    mask_output.mkdir(parents=True, exist_ok=True)
    routing_rows, samples = [], []
    for i, name in enumerate(test_names):
        selected = "adaptive" if switches[i] else "tight_component_box_sam"
        source_path = test_masks[i][1 if switches[i] else 0]
        shutil.copyfile(source_path, mask_output / f"{name}.png")
        source_row = adaptive_rows[name] if switches[i] else tight_rows[name]
        item = _metric(source_row)
        item["role"] = rows_by_name[name]["role"]
        item["selected_candidate"] = selected
        item["selector_score"] = float(scores[i])
        item["tight_component_box_iou"] = float(tight_rows[name]["iou"])
        samples.append(item)
        routing_rows.append({"filename": name, "role": item["role"], "selector_score": float(scores[i]), "margin": chosen_margin, "selected_candidate": selected})
    _write_csv(output / "routing_decisions.csv", routing_rows)
    _write_csv(output / "per_sample.csv", [{"method": METHOD, **item} for item in samples])
    defects = [item for item in samples if item["label"] != 6]
    normals = [item for item in samples if item["label"] == 6]
    legacy_summary, legacy_samples = _legacy_baseline(args.legacy_report, {item["filename"] for item in defects})
    legacy_common = [item for item in defects if item["filename"] in legacy_samples]
    defect_summary = _summarize_defects(defects)
    acceptance = False
    if legacy_summary:
        acceptance = (
            defect_summary["mean_iou"] >= legacy_summary["mean_iou"] + 0.05
            and all(defect_summary["by_label"][label]["mean_iou"] >= value - 0.03 for label, value in legacy_summary["by_label_mean_iou"].items())
        )
    report = {
        "schema_version": 1,
        "method": METHOD,
        "retained": True,
        "policy": {key: policy[key] for key in ("model_name", "margin", "decision")},
        "calibration_selected": winner,
        "test": {
            "switch_fraction": float(switches.mean()),
            "defects": defect_summary,
            "normals": _summarize_normals(normals),
            "paired_iou_over_tight_component_box": _bootstrap_improvement(
                np.asarray([item["iou"] for item in defects]),
                np.asarray([item["tight_component_box_iou"] for item in defects]),
                seed=args.seed,
            ),
        },
        "legacy_sam_m0": legacy_summary,
        "paired_iou_over_legacy_m0": _bootstrap_improvement(
            np.asarray([item["iou"] for item in legacy_common]),
            np.asarray([legacy_samples[item["filename"]]["iou"] for item in legacy_common]),
            seed=args.seed,
        ),
        "legacy_acceptance": {
            "mean_iou_improvement_required": 0.05,
            "maximum_label_iou_regression": 0.03,
            "passed": acceptance,
        },
    }
    write_json_atomic(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--source-experiment-dir", type=Path, default=Path("outputs_shape_routed_sam_v1"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("outputs_candidate_oracle_v1"))
    parser.add_argument("--tight-test-dir", type=Path, default=Path("outputs_component_box_test_v1"))
    parser.add_argument("--adaptive-test-dir", type=Path, default=Path("outputs_training_free_v2"))
    parser.add_argument("--legacy-report", type=Path, default=Path("outputs_runpod/sam_vit_h_all/report.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_cpu_selector_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({"retained": report["retained"], "report": str(args.output_dir / "report.json")}, indent=2))


if __name__ == "__main__":
    main()
