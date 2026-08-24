import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from training_free.pipeline import (
    AdaptiveConfig,
    DensePromptConfig,
    SelectorConfig,
    adaptive_mask,
    dense_heatmap_logits,
    create_split_manifest,
    mask_metrics,
    predict_dense_sam,
    refine_with_sam_candidates,
    select_component_candidate,
)
from training_free.run_experiment import _limited_rows, calibrate_dense_prompt, calibrate_selector


class FakePredictor:
    def __init__(self):
        self.shape = None
        self.set_image_calls = 0
        self.last_prompt = None
        self.predict_calls = 0

    def set_image(self, image):
        self.set_image_calls += 1
        self.shape = image.shape[:2]

    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                multimask_output=True, return_logits=False):
        self.predict_calls += 1
        self.last_prompt = {
            "point_coords": point_coords, "point_labels": point_labels, "box": box,
            "mask_input": mask_input, "multimask_output": multimask_output,
            "return_logits": return_logits,
        }
        if mask_input is not None:
            resized = cv2.resize(mask_input[0], (self.shape[1], self.shape[0])) > 0
            return resized[None], np.ones(1, dtype=np.float32), mask_input
        x0, y0, x1, y1 = np.round(box[0]).astype(int)
        mask = np.zeros(self.shape, dtype=bool)
        mask[y0 : y1 + 1, x0 : x1 + 1] = True
        return np.stack([mask, mask, mask]), np.ones(3, dtype=np.float32), np.zeros((3, 1, 1))


class TrainingFreePipelineTest(unittest.TestCase):
    def test_hysteresis_grows_only_regions_with_high_seed(self):
        score = np.zeros((40, 40), dtype=np.float32)
        score[5:15, 5:15] = 3.0
        score[8:12, 8:12] = 6.0
        score[25:35, 25:35] = 3.0
        mask = adaptive_mask(score, AdaptiveConfig(5.0, 0.5, 0, 0))
        self.assertTrue(mask[6:14, 6:14].all())
        self.assertFalse(mask[25:35, 25:35].any())

    def test_hysteresis_handles_empty_and_border_regions(self):
        empty = adaptive_mask(np.zeros((20, 20), np.float32), AdaptiveConfig())
        self.assertFalse(empty.any())
        score = np.zeros((20, 20), np.float32)
        score[:6, :6] = 7.0
        mask = adaptive_mask(score, AdaptiveConfig(5.0, 0.4, 2, 1))
        self.assertTrue(mask[0, 0])

    def test_metrics(self):
        target = np.zeros((10, 10), bool)
        target[2:6, 2:6] = True
        prediction = target.copy()
        values = mask_metrics(prediction, target)
        self.assertEqual(values["dice"], 1.0)
        self.assertEqual(values["iou"], 1.0)

    def test_selector_rejects_candidate_that_loses_core(self):
        score = np.zeros((30, 30), np.float32)
        score[8:22, 8:22] = 3.0
        score[12:18, 12:18] = 8.0
        base = score >= 3
        bad = base.copy()
        bad[12:18, 12:18] = False
        edge = np.zeros_like(score)
        selected = select_component_candidate(
            base,
            [bad],
            score,
            edge,
            AdaptiveConfig(5.0, 0.5, 0, 0),
            SelectorConfig(minimum_core_recall=0.95),
        )
        np.testing.assert_array_equal(selected, base)

    def test_sam_refines_at_most_three_components(self):
        score = np.zeros((80, 80), np.float32)
        for offset in (5, 25, 45, 65):
            score[offset : offset + 5, 5:10] = 8.0
        base = score > 5
        predictor = FakePredictor()
        result = refine_with_sam_candidates(
            base,
            score,
            np.zeros((80, 80, 3), np.uint8),
            predictor,
            AdaptiveConfig(5.0, 0.5, 0, 0),
            SelectorConfig(gate_margin=100.0),
            component_limit=3,
        )
        self.assertEqual(predictor.predict_calls, 3)
        np.testing.assert_array_equal(result, base)

    def test_selector_calibration_reuses_sam_candidates(self):
        score = np.zeros((32, 32), dtype=np.float32)
        score[10:20, 10:20] = 8.0
        target = score > 5
        record = {
            "score": score,
            "image": np.zeros((32, 32), np.uint8),
            "target": target,
            "row": {"filename": "sample", "label": "3"},
        }
        predictor = FakePredictor()
        result = calibrate_selector([record], predictor, AdaptiveConfig(5.0, 0.5, 0, 0))
        self.assertIn("selector", result)
        self.assertEqual(predictor.predict_calls, 1)

    def test_development_limit_is_label_balanced(self):
        samples = []
        for label, count in (("1", 3), ("2", 2), ("3", 20), ("4", 4), ("5", 1)):
            for index in range(count):
                samples.append({"filename": f"{label}_{index}", "label": label, "role": "defect_test"})
        limited = _limited_rows({"samples": samples}, "defect_test", 10)
        labels = {row["label"] for row in limited}
        self.assertEqual(len(limited), 10)
        self.assertEqual(labels, {"1", "2", "3", "4", "5"})

    def test_split_is_reproducible_and_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "masks").mkdir()
            rows = []
            for label in range(1, 6):
                for index in range(5):
                    rows.append(self._write_sample(root, f"d{label}_{index}", str(label), True))
            for index in range(10):
                rows.append(self._write_sample(root, f"n_{index}", "6", False))
            rows.append(self._write_sample(root, "contaminated", "6", True))
            with (root / "carinthia-s.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=("image_path", "mask_path", "filename", "label"), delimiter=";"
                )
                writer.writeheader()
                writer.writerows(rows)
            first = create_split_manifest(root, 42)
            second = create_split_manifest(root, 42)
            self.assertEqual(first, second)
            names = [row["filename"] for row in first["samples"]]
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(first["excluded"][0]["filename"], "contaminated")
            defect_calibration = [row for row in first["samples"] if row["role"] == "defect_calibration"]
            self.assertEqual(len(defect_calibration), 5)

    @staticmethod
    def _write_sample(root: Path, stem: str, label: str, nonempty: bool) -> dict:
        image_path = Path("images") / f"{stem}.png"
        mask_path = Path("masks") / f"{stem}.png"
        image = np.zeros((16, 16), np.uint8)
        mask = np.zeros((16, 16), np.uint8)
        if nonempty:
            mask[5:8, 5:8] = 255
        cv2.imwrite(str(root / image_path), image)
        cv2.imwrite(str(root / mask_path), mask)
        return {
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "filename": stem,
            "label": label,
        }


if __name__ == "__main__":
    unittest.main()
