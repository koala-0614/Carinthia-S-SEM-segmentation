"""Fail fast on common RunPod environment and upload problems."""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import numpy
    import sklearn
    import torch
    import torchvision
    from segment_anything import SamPredictor  # noqa: F401

    csv_path = args.data_root / "carinthia-s.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV missing: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    missing_images = sum(not (args.data_root / row["image_path"]).exists() for row in rows)
    missing_masks = sum(not (args.data_root / row["mask_path"]).exists() for row in rows)
    if missing_images or missing_masks:
        raise RuntimeError(f"Dataset incomplete: {missing_images=} {missing_masks=}")
    if len(rows) != 4591:
        raise RuntimeError(f"Expected 4591 CSV rows, found {len(rows)}")

    if not args.checkpoint.exists() or args.checkpoint.stat().st_size < 300_000_000:
        raise RuntimeError(f"Checkpoint is missing or truncated: {args.checkpoint}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Start a GPU Pod with a CUDA PyTorch template.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(args.output_root)
    if disk.free < 10 * 1024**3:
        raise RuntimeError(f"Less than 10 GiB free at {args.output_root}: {disk.free / 1024**3:.1f} GiB")

    labels = Counter(row["label"] for row in rows)
    properties = torch.cuda.get_device_properties(0)
    print(f"python packages: torch={torch.__version__}, torchvision={torchvision.__version__}")
    print(f"python packages: numpy={numpy.__version__}, opencv={cv2.__version__}, sklearn={sklearn.__version__}")
    print(f"GPU: {properties.name}, VRAM={properties.total_memory / 1024**3:.1f} GiB")
    print(f"dataset: {len(rows)} rows, labels={dict(sorted(labels.items()))}")
    print(f"checkpoint: {args.checkpoint} ({args.checkpoint.stat().st_size / 1024**3:.2f} GiB)")
    print(f"output free space: {disk.free / 1024**3:.1f} GiB")
    print("preflight: OK")


if __name__ == "__main__":
    main()

