"""Build SEM anomaly heatmaps from a label-6 no-visible-defect reference set.

The ground-truth masks are used only for evaluation and visualization. They do
not participate in reference construction or heatmap generation.

Example:
    python heatmaps/normal_difference.py --data-root data --samples-per-label 5
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def normalize01(array: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((array - low) / max(high - low, 1e-6), 0.0, 1.0)


def build_reference(data_root: Path, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    clean_rows = []
    normal_images = []
    for row in rows:
        if row["label"] != "6":
            continue
        mask = load_gray(data_root / row["mask_path"])
        if np.any(mask > 127):
            continue
        clean_rows.append(row)
        normal_images.append(load_gray(data_root / row["image_path"]))

    stack = np.stack(normal_images).astype(np.float32)
    template = np.median(stack, axis=0).astype(np.float32)
    mad = np.median(np.abs(stack - template[None]), axis=0).astype(np.float32)
    return template, mad, clean_rows


def difference_heatmap(
    image: np.ndarray,
    template: np.ndarray,
    mad: np.ndarray,
    sigma: float,
    mad_floor: float,
) -> tuple[np.ndarray, float]:
    image_float = image.astype(np.float32)
    brightness_offset = float(np.median(image_float - template))
    aligned = image_float - brightness_offset
    robust_scale = 1.4826 * mad + mad_floor
    score = np.abs(aligned - template) / robust_scale
    if sigma > 0:
        score = cv2.GaussianBlur(score, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return score.astype(np.float32), brightness_offset


def select_defects(
    rows: list[dict], samples_per_label: int, seed: int, all_defects: bool = False
) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["label"] != "6":
            by_label[row["label"]].append(row)

    selected = []
    for label, label_rows in sorted(by_label.items()):
        if all_defects:
            selected.extend(sorted(label_rows, key=lambda row: row["filename"]))
            continue
        count = min(samples_per_label, len(label_rows))
        indices = rng.choice(len(label_rows), size=count, replace=False)
        selected.extend(label_rows[int(index)] for index in indices)
    return selected


def colorize(gray01: np.ndarray) -> np.ndarray:
    gray = np.round(gray01 * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def save_outputs(
    output_dir: Path,
    row: dict,
    image: np.ndarray,
    gt: np.ndarray,
    heatmap: np.ndarray,
    normalized: np.ndarray,
    raw_only: bool = False,
) -> None:
    stem = row["filename"]
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.save(raw_dir / f"{stem}.npy", heatmap.astype(np.float32))
    if raw_only:
        return

    gray_dir = output_dir / "gray"
    overlay_dir = output_dir / "overlay"
    montage_dir = output_dir / "montage"
    for directory in (gray_dir, overlay_dir, montage_dir):
        directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(gray_dir / f"{stem}.png"), np.round(normalized * 255).astype(np.uint8))

    image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    heat_color = colorize(normalized)
    overlay = cv2.addWeighted(image_bgr, 0.55, heat_color, 0.45, 0)
    cv2.imwrite(str(overlay_dir / f"{stem}.png"), overlay)

    gt_view = np.zeros_like(image_bgr)
    gt_view[gt] = (255, 255, 255)
    montage = np.concatenate((image_bgr, heat_color, overlay, gt_view), axis=1)
    cv2.putText(montage, "SEM", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(montage, "heatmap", (488, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(montage, "overlay", (968, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(montage, "GT", (1448, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    cv2.imwrite(str(montage_dir / f"label{row['label']}_{stem}.jpg"), montage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("heatmaps/output/difference"))
    parser.add_argument("--samples-per-label", type=int, default=5)
    parser.add_argument("--all-defects", action="store_true", help="Process every label 1-5 image.")
    parser.add_argument("--raw-only", action="store_true", help="Save only SAM-ready float32 .npy maps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--mad-floor", type=float, default=2.0)
    parser.add_argument("--display-low-percentile", type=float, default=50.0)
    parser.add_argument("--display-high-percentile", type=float, default=99.5)
    args = parser.parse_args()

    with (args.data_root / "carinthia-s.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))

    template, mad, normal_rows = build_reference(args.data_root, rows)
    selected = select_defects(rows, args.samples_per_label, args.seed, args.all_defects)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / "normal_median.png"), np.round(template).astype(np.uint8))
    mad_view = normalize01(mad, 0.0, float(np.percentile(mad, 99.5)))
    cv2.imwrite(str(args.output_dir / "normal_mad.png"), np.round(mad_view * 255).astype(np.uint8))

    metrics = []
    for row in selected:
        image = load_gray(args.data_root / row["image_path"])
        gt = load_gray(args.data_root / row["mask_path"]) > 127
        heatmap, offset = difference_heatmap(image, template, mad, args.sigma, args.mad_floor)
        low = float(np.percentile(heatmap, args.display_low_percentile))
        high = float(np.percentile(heatmap, args.display_high_percentile))
        normalized = normalize01(heatmap, low, high)
        save_outputs(args.output_dir, row, image, gt, heatmap, normalized, args.raw_only)

        flat_gt = gt.reshape(-1)
        flat_score = heatmap.reshape(-1)
        core = heatmap >= np.percentile(heatmap, 99.0)
        peak_yx = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
        metrics.append(
            {
                "filename": row["filename"],
                "label": int(row["label"]),
                "gt_fraction": float(gt.mean()),
                "brightness_offset": offset,
                "pixel_auroc": float(roc_auc_score(flat_gt, flat_score)),
                "pixel_ap": float(average_precision_score(flat_gt, flat_score)),
                "peak_inside_gt": bool(gt[peak_yx]),
                "top1pct_precision": float(gt[core].mean()),
                "top1pct_recall": float(np.logical_and(gt, core).sum() / max(gt.sum(), 1)),
            }
        )

    report = {
        "method": "pixelwise_normal_median_mad_difference",
        "normal_label": 6,
        "normal_reference_count": len(normal_rows),
        "excluded_nonempty_normal_masks": 227 - len(normal_rows),
        "sigma": args.sigma,
        "mad_floor": args.mad_floor,
        "sample_count": len(metrics),
        "all_defects": args.all_defects,
        "mean_pixel_auroc": float(np.mean([item["pixel_auroc"] for item in metrics])),
        "mean_pixel_ap": float(np.mean([item["pixel_ap"] for item in metrics])),
        "peak_inside_gt_rate": float(np.mean([item["peak_inside_gt"] for item in metrics])),
        "mean_top1pct_precision": float(np.mean([item["top1pct_precision"] for item in metrics])),
        "mean_top1pct_recall": float(np.mean([item["top1pct_recall"] for item in metrics])),
        "samples": metrics,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
    print(f"saved heatmaps to: {args.output_dir}")


if __name__ == "__main__":
    main()
