"""Run the reproducible training-free SEM anomaly segmentation experiment.

Example:
    python -m training_free.run_experiment --data-root data \
      --output-dir outputs_training_free_v2 --method adaptive --phase all
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from .pipeline import (
    AdaptiveConfig,
    DenseBoxPromptConfig,
    DensePromptConfig,
    SHAPE_ROUTER_PRESETS,
    SelectorConfig,
    ShapeRouterConfig,
    adaptive_mask,
    build_reference,
    calibration_objective,
    component_masks,
    create_split_manifest,
    difference_heatmap,
    dense_heatmap_logits,
    load_gray,
    load_rgb,
    mask_metrics,
    normalized_edge_map,
    predict_dense_box_sam_from_set_image,
    predict_dense_component_box_sam_from_set_image,
    predict_dense_sam_from_set_image,
    predict_shape_routed_sam_from_set_image,
    read_rows,
    sam_component_candidates,
    select_component_candidate,
    selector_grid,
    should_use_component_box,
    write_json_atomic,
)


THRESHOLD_GRID = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
DENSE_THRESHOLD_GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
DENSE_TEMPERATURE_GRID = (0.5, 1.0, 2.0, 4.0)
HIGH_GRID = (4.0, 5.0, 6.0, 8.0, 10.0)
LOW_RATIO_GRID = (0.25, 0.4, 0.55, 0.7)
CLOSING_GRID = (0, 2, 4, 8)
MIN_AREA_GRID = (0, 16, 64)


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Split manifest does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _limited_rows(manifest: dict, role: str, maximum: int) -> list[dict]:
    rows = [row for row in manifest["samples"] if row["role"] == role]
    if maximum <= 0 or len(rows) <= maximum:
        return rows
    if not role.startswith("defect_"):
        return rows[:maximum]
    groups = {label: [row for row in rows if row["label"] == label] for label in "12345"}
    selected = []
    offset = 0
    while len(selected) < maximum:
        added = False
        for label in "12345":
            if offset < len(groups[label]) and len(selected) < maximum:
                selected.append(groups[label][offset])
                added = True
        if not added:
            break
        offset += 1
    return selected


def _record(data_root: Path, row: dict, template: np.ndarray, mad: np.ndarray) -> dict:
    image = load_gray(data_root / row["image_path"])
    target = load_gray(data_root / row["mask_path"]) > 127
    return {
        "row": row,
        "image": image,
        "target": target,
        "score": difference_heatmap(image, template, mad),
    }


def _records(data_root: Path, rows: list[dict], template: np.ndarray, mad: np.ndarray) -> list[dict]:
    return [_record(data_root, row, template, mad) for row in rows]


def _score_config(records: list[dict], predict) -> tuple[float, list[dict]]:
    metrics = []
    for record in records:
        values = mask_metrics(predict(record["score"]), record["target"])
        values.update(filename=record["row"]["filename"], label=int(record["row"]["label"]))
        metrics.append(values)
    return calibration_objective(metrics), metrics


def _best_trial(trials: list[dict]) -> dict:
    # Stable ordering makes exact ties prefer the first, simpler configuration.
    return max(enumerate(trials), key=lambda item: (item[1]["objective"], -item[0]))[1]


def calibrate_segmentation(records: list[dict]) -> dict:
    threshold_trials = []
    for threshold in THRESHOLD_GRID:
        objective, _ = _score_config(records, lambda score, value=threshold: score >= value)
        threshold_trials.append({"threshold": threshold, "objective": objective})
    best_threshold = _best_trial(threshold_trials)

    hysteresis_trials = []
    for high in HIGH_GRID:
        for ratio in LOW_RATIO_GRID:
            config = AdaptiveConfig(high, ratio, 0, 0)
            objective, _ = _score_config(records, lambda score, value=config: adaptive_mask(score, value))
            hysteresis_trials.append({"config": asdict(config), "objective": objective})
    best_hysteresis = AdaptiveConfig(**_best_trial(hysteresis_trials)["config"])

    morphology_trials = []
    for closing in CLOSING_GRID:
        for minimum_area in MIN_AREA_GRID:
            config = AdaptiveConfig(
                best_hysteresis.high_threshold,
                best_hysteresis.low_high_ratio,
                closing,
                minimum_area,
            )
            objective, _ = _score_config(records, lambda score, value=config: adaptive_mask(score, value))
            morphology_trials.append({"config": asdict(config), "objective": objective})
    best_adaptive = _best_trial(morphology_trials)
    return {
        "selection_metric": "0.5 * defect image-mean Dice + 0.5 * label-macro Dice",
        "threshold": best_threshold["threshold"],
        "adaptive": best_adaptive["config"],
        "objective": {
            "threshold": best_threshold["objective"],
            "adaptive": best_adaptive["objective"],
        },
        "search": {
            "threshold_trials": threshold_trials,
            "hysteresis_trials": hysteresis_trials,
            "morphology_trials": morphology_trials,
        },
    }


def _compose_sam_prediction(record: dict, predictor, adaptive: AdaptiveConfig, selector: SelectorConfig) -> np.ndarray:
    base = adaptive_mask(record["score"], adaptive)
    image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
    predictor.set_image(image_rgb)
    edge = normalized_edge_map(image_rgb)
    result = base.copy()
    for component in component_masks(base, record["score"], 3):
        candidates = sam_component_candidates(predictor, component, record["score"], adaptive)
        selected = select_component_candidate(
            component, candidates, record["score"], edge, adaptive, selector
        )
        result[component] = False
        result |= selected
    return result


def calibrate_selector(records: list[dict], predictor, adaptive: AdaptiveConfig) -> dict:
    selectors = selector_grid()
    accumulated: list[list[dict]] = [[] for _ in selectors]
    for index, record in enumerate(records, start=1):
        base = adaptive_mask(record["score"], adaptive)
        image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
        predictor.set_image(image_rgb)
        edge = normalized_edge_map(image_rgb)
        prepared_components = [
            (component, sam_component_candidates(predictor, component, record["score"], adaptive))
            for component in component_masks(base, record["score"], 3)
        ]
        for selector_index, selector in enumerate(selectors):
            prediction = base.copy()
            for component, candidates in prepared_components:
                selected = select_component_candidate(
                    component, candidates, record["score"], edge, adaptive, selector
                )
                prediction[component] = False
                prediction |= selected
            values = mask_metrics(prediction, record["target"])
            values["label"] = int(record["row"]["label"])
            accumulated[selector_index].append(values)
        print(f"SAM selector calibration [{index}/{len(records)}] {record['row']['filename']}")
    trials = [
        {"config": asdict(selector), "objective": calibration_objective(metrics)}
        for selector, metrics in zip(selectors, accumulated)
    ]
    best = _best_trial(trials)
    return {"selector": best["config"], "objective": best["objective"], "trials": trials}


def _compose_dense_prediction(record: dict, predictor, config: DensePromptConfig) -> np.ndarray:
    image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
    predictor.set_image(image_rgb)
    return predict_dense_sam_from_set_image(predictor, record["score"], config)


def calibrate_dense_prompt(records: list[dict], predictor) -> dict:
    """Select one global threshold/temperature pair; never select per test image."""
    configs = [
        DensePromptConfig(threshold=threshold, temperature=temperature)
        for threshold in DENSE_THRESHOLD_GRID
        for temperature in DENSE_TEMPERATURE_GRID
    ]
    accumulated: list[list[dict]] = [[] for _ in configs]
    for index, record in enumerate(records, start=1):
        image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
        predictor.set_image(image_rgb)
        for config_index, config in enumerate(configs):
            prediction = predict_dense_sam_from_set_image(predictor, record["score"], config)
            values = mask_metrics(prediction, record["target"])
            values["label"] = int(record["row"]["label"])
            accumulated[config_index].append(values)
        print(f"DenseSAM calibration [{index}/{len(records)}] {record['row']['filename']}")
    trials = [
        {"config": asdict(config), "objective": calibration_objective(metrics)}
        for config, metrics in zip(configs, accumulated)
    ]
    best = _best_trial(trials)
    return {
        "dense_prompt": best["config"],
        "objective": best["objective"],
        "trials": trials,
    }


def _compose_dense_box_prediction(
    record: dict,
    predictor,
    config: DenseBoxPromptConfig,
) -> np.ndarray:
    image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
    predictor.set_image(image_rgb)
    return predict_dense_box_sam_from_set_image(predictor, record["score"], config)


def calibrate_dense_box_prompt(records: list[dict], predictor) -> dict:
    """Calibrate dense logits while using one fixed-policy coverage box."""
    configs = [
        DenseBoxPromptConfig(threshold=threshold, temperature=temperature)
        for threshold in DENSE_THRESHOLD_GRID
        for temperature in DENSE_TEMPERATURE_GRID
    ]
    accumulated: list[list[dict]] = [[] for _ in configs]
    for index, record in enumerate(records, start=1):
        image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
        predictor.set_image(image_rgb)
        for config_index, config in enumerate(configs):
            prediction = predict_dense_box_sam_from_set_image(predictor, record["score"], config)
            values = mask_metrics(prediction, record["target"])
            values["label"] = int(record["row"]["label"])
            accumulated[config_index].append(values)
        print(
            f"DenseBoxSAM calibration [{index}/{len(records)}] {record['row']['filename']}"
        )
    trials = [
        {"config": asdict(config), "objective": calibration_objective(metrics)}
        for config, metrics in zip(configs, accumulated)
    ]
    best = _best_trial(trials)
    return {
        "dense_box_prompt": best["config"],
        "objective": best["objective"],
        "trials": trials,
    }



def _compose_shape_prediction(
    record: dict,
    predictor,
    dense_config: DensePromptConfig,
    router: ShapeRouterConfig,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
    predictor.set_image(image_rgb)
    return predict_shape_routed_sam_from_set_image(
        predictor, record["score"], dense_config, router
    )


def calibrate_shape_router(records: list[dict], predictor) -> dict:
    """Jointly calibrate dense logits and a GT-free compactness router."""
    dense_configs = [
        DensePromptConfig(threshold=threshold, temperature=temperature)
        for threshold in DENSE_THRESHOLD_GRID
        for temperature in DENSE_TEMPERATURE_GRID
    ]
    geometry_router = SHAPE_ROUTER_PRESETS[0]
    prepared: list[list[dict]] = [[] for _ in dense_configs]
    for index, record in enumerate(records, start=1):
        image_rgb = cv2.cvtColor(record["image"], cv2.COLOR_GRAY2RGB)
        predictor.set_image(image_rgb)
        label = int(record["row"]["label"])
        for config_index, dense_config in enumerate(dense_configs):
            dense_prediction = predict_dense_sam_from_set_image(
                predictor, record["score"], dense_config
            )
            box_prediction, features = predict_dense_component_box_sam_from_set_image(
                predictor, record["score"], dense_config, geometry_router
            )
            dense_values = mask_metrics(dense_prediction, record["target"])
            dense_values["label"] = label
            box_values = mask_metrics(box_prediction, record["target"])
            box_values["label"] = label
            prepared[config_index].append(
                {"dense": dense_values, "box": box_values, "features": features}
            )
        print(
            f"ShapeRouter calibration [{index}/{len(records)}] {record['row']['filename']}"
        )

    trials = []
    for dense_config, samples in zip(dense_configs, prepared):
        dense_only_objective = calibration_objective([sample["dense"] for sample in samples])
        for router in SHAPE_ROUTER_PRESETS:
            selected = []
            routed_by_label: dict[int, list[bool]] = defaultdict(list)
            for sample in samples:
                use_box = should_use_component_box(sample["features"], router)
                selected.append(sample["box"] if use_box else sample["dense"])
                routed_by_label[int(sample["dense"]["label"])].append(use_box)
            routed_count = sum(sum(values) for values in routed_by_label.values())
            trials.append({
                "dense_prompt": asdict(dense_config),
                "router": asdict(router),
                "objective": calibration_objective(selected),
                "dense_only_objective": dense_only_objective,
                "routed_fraction": float(routed_count / max(len(samples), 1)),
                "routed_fraction_by_label": {
                    str(label): float(np.mean(values))
                    for label, values in sorted(routed_by_label.items())
                },
            })
    best = _best_trial(trials)
    return {
        "shape_dense_prompt": best["dense_prompt"],
        "shape_router": best["router"],
        "objective": best["objective"],
        "dense_only_objective": best["dense_only_objective"],
        "routed_fraction": best["routed_fraction"],
        "routed_fraction_by_label": best["routed_fraction_by_label"],
        "trials": trials,
    }



def _summarize_defects(samples: list[dict]) -> dict:
    if not samples:
        return {}
    by_label = {}
    for label in range(1, 6):
        group = [sample for sample in samples if sample["label"] == label]
        if group:
            by_label[str(label)] = {
                "count": len(group),
                **{f"mean_{key}": float(np.mean([item[key] for item in group]))
                   for key in ("dice", "iou", "precision", "recall")},
            }
    areas = np.asarray([sample["target_fraction"] for sample in samples])
    boundaries = np.quantile(areas, [1 / 3, 2 / 3])
    size_groups = {}
    for name, keep in (
        ("small", areas <= boundaries[0]),
        ("medium", (areas > boundaries[0]) & (areas <= boundaries[1])),
        ("large", areas > boundaries[1]),
    ):
        group = [sample for sample, selected in zip(samples, keep) if selected]
        size_groups[name] = {
            "count": len(group),
            "mean_iou": float(np.mean([x["iou"] for x in group])) if group else None,
        }
    return {
        "count": len(samples),
        "mean_dice": float(np.mean([item["dice"] for item in samples])),
        "median_dice": float(np.median([item["dice"] for item in samples])),
        "mean_iou": float(np.mean([item["iou"] for item in samples])),
        "median_iou": float(np.median([item["iou"] for item in samples])),
        "mean_precision": float(np.mean([item["precision"] for item in samples])),
        "mean_recall": float(np.mean([item["recall"] for item in samples])),
        "label_macro_dice": float(np.mean([value["mean_dice"] for value in by_label.values()])),
        "label_macro_iou": float(np.mean([value["mean_iou"] for value in by_label.values()])),
        "by_label": by_label,
        "by_target_size": size_groups,
    }


def _summarize_normals(samples: list[dict]) -> dict:
    if not samples:
        return {}
    fractions = np.asarray([item["predicted_fraction"] for item in samples])
    return {
        "count": len(samples),
        "mean_predicted_fraction": float(fractions.mean()),
        "p95_predicted_fraction": float(np.quantile(fractions, 0.95)),
        "false_positive_rate_at_0.1pct_area": float(np.mean(fractions > 0.001)),
    }


def _bootstrap_improvement(new: np.ndarray, baseline: np.ndarray, seed: int = 42) -> dict:
    difference = new - baseline
    if not len(difference):
        return {}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(difference), size=(2000, len(difference)))
    values = difference[indices].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "samples": 2000,
    }


def _legacy_baseline(path: Path, test_filenames: set[str]) -> tuple[dict, dict[str, dict]]:
    if not path.exists():
        return {}, {}
    report = json.loads(path.read_text(encoding="utf-8"))
    samples = {
        item["filename"]: {"iou": float(item["candidate_iou"][0]), "label": int(item["label"])}
        for item in report.get("samples", [])
        if item["filename"] in test_filenames and item.get("candidate_iou")
    }
    if not samples:
        return {}, {}
    by_label = {
        str(label): float(np.mean([x["iou"] for x in samples.values() if x["label"] == label]))
        for label in range(1, 6)
        if any(x["label"] == label for x in samples.values())
    }
    return {
        "count": len(samples),
        "mean_iou": float(np.mean([item["iou"] for item in samples.values()])),
        "by_label_mean_iou": by_label,
    }, samples


def evaluate(
    data_root: Path,
    output_dir: Path,
    manifest: dict,
    calibration: dict,
    template: np.ndarray,
    mad: np.ndarray,
    methods: list[str],
    predictor,
    maximum_test: int,
    legacy_report: Path,
    save_masks: bool,
) -> dict:
    defect_rows = _limited_rows(manifest, "defect_test", maximum_test)
    normal_rows = _limited_rows(manifest, "normal_test", maximum_test)
    all_rows = defect_rows + normal_rows
    adaptive = AdaptiveConfig(**calibration["adaptive"])
    selector = SelectorConfig(**calibration["selector"]) if "selector" in calibration else None
    dense = DensePromptConfig(**calibration["dense_prompt"]) if "dense_prompt" in calibration else None
    dense_box = (
        DenseBoxPromptConfig(**calibration["dense_box_prompt"])
        if "dense_box_prompt" in calibration else None
    )
    shape_dense = (
        DensePromptConfig(**calibration["shape_dense_prompt"])
        if "shape_dense_prompt" in calibration else None
    )
    shape_router = (
        ShapeRouterConfig(**calibration["shape_router"]) if "shape_router" in calibration else None
    )
    per_method: dict[str, list[dict]] = defaultdict(list)
    csv_rows = []

    for index, row in enumerate(all_rows, start=1):
        record = _record(data_root, row, template, mad)
        predictions = {}
        prediction_metadata = {}
        if "threshold" in methods:
            predictions["threshold"] = record["score"] >= calibration["threshold"]
        if "adaptive" in methods or "sam_refined" in methods:
            predictions["adaptive"] = adaptive_mask(record["score"], adaptive)
        if "sam_refined" in methods:
            if predictor is None or selector is None:
                raise RuntimeError("sam_refined evaluation requires predictor and calibrated selector")
            predictions["sam_refined"] = _compose_sam_prediction(record, predictor, adaptive, selector)
        if "dense_sam" in methods:
            if predictor is None or dense is None:
                raise RuntimeError("dense_sam evaluation requires predictor and calibrated dense_prompt")
            predictions["dense_sam"] = _compose_dense_prediction(record, predictor, dense)
        if "dense_box_sam" in methods:
            if predictor is None or dense_box is None:
                raise RuntimeError(
                    "dense_box_sam evaluation requires predictor and calibrated dense_box_prompt"
                )
            predictions["dense_box_sam"] = _compose_dense_box_prediction(
                record, predictor, dense_box
            )

        if "shape_routed_sam" in methods:
            if predictor is None or shape_dense is None or shape_router is None:
                raise RuntimeError(
                    "shape_routed_sam evaluation requires calibrated shape prompt and router"
                )
            prediction, metadata = _compose_shape_prediction(
                record, predictor, shape_dense, shape_router
            )
            predictions["shape_routed_sam"] = prediction
            prediction_metadata["shape_routed_sam"] = metadata
        for method in methods:
            prediction = predictions[method]
            values = mask_metrics(prediction, record["target"])
            item = {
                "filename": row["filename"],
                "label": int(row["label"]),
                "role": row["role"],
                "target_fraction": float(record["target"].mean()),
                **values,
                **prediction_metadata.get(method, {}),
            }
            if int(row["label"]) != 6:
                flat_target = record["target"].reshape(-1)
                flat_score = record["score"].reshape(-1)
                item["heatmap_auroc"] = float(roc_auc_score(flat_target, flat_score))
                item["heatmap_ap"] = float(average_precision_score(flat_target, flat_score))
            per_method[method].append(item)
            csv_rows.append({"method": method, **item})
            if save_masks:
                mask_dir = output_dir / method / "masks"
                mask_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_dir / f"{row['filename']}.png"), prediction.astype(np.uint8) * 255)
        print(f"evaluation [{index}/{len(all_rows)}] {row['filename']}")

    fieldnames = sorted({key for row in csv_rows for key in row})
    with (output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    test_names = {row["filename"] for row in defect_rows}
    legacy_summary, legacy_samples = _legacy_baseline(legacy_report, test_names)
    report = {
        "schema_version": 1,
        "limited_test_samples_per_role": maximum_test,
        "methods": {},
        "legacy_sam_m0": legacy_summary,
    }
    for method, samples in per_method.items():
        defects = [item for item in samples if item["label"] != 6]
        normals = [item for item in samples if item["label"] == 6]
        summary = {"defects": _summarize_defects(defects), "normals": _summarize_normals(normals)}
        common = [item for item in defects if item["filename"] in legacy_samples]
        if common:
            summary["paired_iou_improvement_over_legacy_m0"] = _bootstrap_improvement(
                np.asarray([item["iou"] for item in common]),
                np.asarray([legacy_samples[item["filename"]]["iou"] for item in common]),
            )
        report["methods"][method] = summary

    successful_methods = []
    if legacy_summary:
        for method, summary in report["methods"].items():
            defects = summary["defects"]
            mean_ok = defects["mean_iou"] >= legacy_summary["mean_iou"] + 0.05
            label_ok = all(
                defects["by_label"][label]["mean_iou"] >= value - 0.03
                for label, value in legacy_summary["by_label_mean_iou"].items()
                if label in defects["by_label"]
            )
            if mean_ok and label_ok:
                successful_methods.append(method)
    report["acceptance"] = {
        "mean_iou_improvement_required": 0.05,
        "maximum_label_iou_regression": 0.03,
        "successful_methods": successful_methods,
        "passed": bool(successful_methods),
    }
    write_json_atomic(output_dir / "report.json", report)
    return report


def load_sam(checkpoint: Path, device: str):
    from sam_feedback.iterative_prompt_feedback import load_sam_predictor

    return load_sam_predictor(checkpoint, "vit_h", device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase", choices=("split", "calibrate", "evaluate", "all"), default="all")
    parser.add_argument(
        "--method",
        choices=("threshold", "adaptive", "sam_refined", "dense_sam", "dense_box_sam", "shape_routed_sam", "all"),
        default="all",
    )
    parser.add_argument("--max-calibration", type=int, default=0, help="Development/smoke limit; 0 uses all.")
    parser.add_argument("--max-test", type=int, default=0, help="Development/smoke limit per role; 0 uses all.")
    parser.add_argument("--no-save-masks", action="store_true")
    parser.add_argument(
        "--legacy-report",
        type=Path,
        default=Path("outputs_runpod/sam_vit_h_all/report.json"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "split_manifest.json"
    calibration_path = args.output_dir / "calibration.json"
    reference_path = args.output_dir / "normal_reference.npz"

    if args.phase in ("split", "all") and not manifest_path.exists():
        manifest = create_split_manifest(args.data_root, args.seed)
        write_json_atomic(manifest_path, manifest)
    elif manifest_path.exists():
        manifest = _load_manifest(manifest_path)
        if int(manifest["seed"]) != args.seed:
            raise ValueError(f"Existing manifest seed={manifest['seed']} differs from --seed={args.seed}")
    else:
        raise FileNotFoundError(f"Run --phase split first: {manifest_path}")
    if args.phase == "split":
        print(f"saved split manifest: {manifest_path}")
        return

    if reference_path.exists():
        reference = np.load(reference_path)
        template, mad = reference["template"], reference["mad"]
    else:
        template, mad = build_reference(args.data_root, manifest["samples"])
        np.savez_compressed(reference_path, template=template, mad=mad)

    needs_selector = args.method in ("sam_refined", "all")
    needs_dense = args.method in ("dense_sam", "all")
    needs_dense_box = args.method in ("dense_box_sam", "all")
    needs_shape = args.method in ("shape_routed_sam", "all")
    needs_sam = needs_selector or needs_dense or needs_dense_box or needs_shape
    predictor = None
    if needs_sam:
        if args.checkpoint is None:
            parser.error("--checkpoint is required for SAM methods")
        predictor = load_sam(args.checkpoint, args.device)

    if args.phase in ("calibrate", "all"):
        calibration_rows = _limited_rows(manifest, "defect_calibration", args.max_calibration)
        records = _records(args.data_root, calibration_rows, template, mad)
        calibration = calibrate_segmentation(records)
        calibration.update({
            "seed": args.seed,
            "calibration_sample_count": len(records),
            "limited_calibration_samples": args.max_calibration,
            "normal_calibration_policy": "reported only; no optimization constraint",
        })
        normal_rows = _limited_rows(manifest, "normal_calibration", args.max_calibration)
        normal_records = _records(args.data_root, normal_rows, template, mad)
        normal_threshold = [
            {"predicted_fraction": float((record["score"] >= calibration["threshold"]).mean())}
            for record in normal_records
        ]
        adaptive_config = AdaptiveConfig(**calibration["adaptive"])
        normal_adaptive = [
            {"predicted_fraction": float(adaptive_mask(record["score"], adaptive_config).mean())}
            for record in normal_records
        ]
        calibration["normal_calibration"] = {
            "count": len(normal_records),
            "threshold": _summarize_normals(normal_threshold),
            "adaptive": _summarize_normals(normal_adaptive),
        }
        if needs_dense:
            dense_result = calibrate_dense_prompt(records, predictor)
            calibration["dense_prompt"] = dense_result["dense_prompt"]
            calibration["dense_prompt_objective"] = dense_result["objective"]
            calibration["dense_prompt_trials"] = dense_result["trials"]
            dense_config = DensePromptConfig(**calibration["dense_prompt"])
            normal_dense = [
                mask_metrics(_compose_dense_prediction(record, predictor, dense_config), record["target"])
                for record in normal_records
            ]
            calibration["normal_calibration"]["dense_sam"] = _summarize_normals(normal_dense)
        if needs_dense_box:
            dense_box_result = calibrate_dense_box_prompt(records, predictor)
            calibration["dense_box_prompt"] = dense_box_result["dense_box_prompt"]
            calibration["dense_box_prompt_objective"] = dense_box_result["objective"]
            calibration["dense_box_prompt_trials"] = dense_box_result["trials"]
            dense_box_config = DenseBoxPromptConfig(**calibration["dense_box_prompt"])
            normal_dense_box = [
                mask_metrics(
                    _compose_dense_box_prediction(record, predictor, dense_box_config),
                    record["target"],
                )
                for record in normal_records
            ]
            calibration["normal_calibration"]["dense_box_sam"] = _summarize_normals(
                normal_dense_box
            )
        if needs_shape:
            shape_result = calibrate_shape_router(records, predictor)
            calibration["shape_dense_prompt"] = shape_result["shape_dense_prompt"]
            calibration["shape_router"] = shape_result["shape_router"]
            calibration["shape_router_objective"] = shape_result["objective"]
            calibration["shape_dense_only_objective"] = shape_result["dense_only_objective"]
            calibration["shape_calibration_routed_fraction"] = shape_result["routed_fraction"]
            calibration["shape_calibration_routed_fraction_by_label"] = (
                shape_result["routed_fraction_by_label"]
            )
            calibration["shape_router_trials"] = shape_result["trials"]
            shape_dense_config = DensePromptConfig(**calibration["shape_dense_prompt"])
            shape_router_config = ShapeRouterConfig(**calibration["shape_router"])
            normal_shape_results = [
                _compose_shape_prediction(
                    record, predictor, shape_dense_config, shape_router_config
                )
                for record in normal_records
            ]
            normal_shape_metrics = [
                mask_metrics(prediction, record["target"])
                for (prediction, _), record in zip(normal_shape_results, normal_records)
            ]
            normal_shape_summary = _summarize_normals(normal_shape_metrics)
            normal_shape_summary["routed_fraction"] = float(
                sum(bool(metadata["used_box"]) for _, metadata in normal_shape_results)
                / max(len(normal_shape_results), 1)
            )
            calibration["normal_calibration"]["shape_routed_sam"] = normal_shape_summary
        if needs_selector:
            selector_result = calibrate_selector(records, predictor, adaptive_config)
            calibration["selector"] = selector_result["selector"]
            calibration["selector_objective"] = selector_result["objective"]
            calibration["selector_trials"] = selector_result["trials"]
        write_json_atomic(calibration_path, calibration)
    else:
        if not calibration_path.exists():
            raise FileNotFoundError(f"Run --phase calibrate first: {calibration_path}")
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if args.phase == "calibrate":
        print(f"saved calibration: {calibration_path}")
        return

    methods = (
        ["threshold", "adaptive", "sam_refined", "dense_sam", "dense_box_sam", "shape_routed_sam"]
        if args.method == "all" else [args.method]
    )
    report = evaluate(
        args.data_root,
        args.output_dir,
        manifest,
        calibration,
        template,
        mad,
        methods,
        predictor,
        args.max_test,
        args.legacy_report,
        not args.no_save_masks,
    )
    print(json.dumps(report["acceptance"], indent=2))
    print(f"saved report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
