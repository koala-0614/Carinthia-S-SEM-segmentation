import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from training_free.pipeline import AdaptiveConfig, DensePromptConfig, ShapeRouterConfig
from training_free.run_candidate_oracle import analyze_records, generate_candidates


class OracleFakePredictor:
    def __init__(self):
        self.shape = None
        self.set_image_calls = 0
        self.predict_calls = 0

    def set_image(self, image):
        self.shape = image.shape[:2]
        self.set_image_calls += 1

    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                multimask_output=True, return_logits=False):
        self.predict_calls += 1
        mask = cv2.resize(mask_input[0], (self.shape[1], self.shape[0])) > 0
        if box is not None:
            clipped = np.zeros_like(mask)
            x0, y0, x1, y1 = np.asarray(box, dtype=int)
            clipped[y0:y1 + 1, x0:x1 + 1] = mask[y0:y1 + 1, x0:x1 + 1]
            mask = clipped
        return mask[None], np.asarray([0.75], np.float32), mask_input


def sample_record():
    score = np.zeros((64, 64), np.float32)
    score[20:40, 20:40] = 12.0
    return {
        "image": np.zeros((64, 64), np.uint8),
        "score": score,
        "target": score >= 10.0,
        "row": {"filename": "sample.png", "label": "4", "role": "defect_calibration"},
    }


class CandidateOracleTest(unittest.TestCase):
    def test_three_candidates_share_one_embedding_and_use_two_decodes(self):
        predictor = OracleFakePredictor()
        candidates, metadata = generate_candidates(
            sample_record(), predictor, DensePromptConfig(10.0, 1.0),
            ShapeRouterConfig(name="loose"), AdaptiveConfig(10.0, 0.55, 0, 0),
        )
        self.assertEqual(set(candidates), {"dense_only", "component_box", "adaptive"})
        self.assertEqual(predictor.set_image_calls, 1)
        self.assertEqual(predictor.predict_calls, 2)
        self.assertEqual(metadata["dense_only_sam_predicted_iou"], 0.75)
        self.assertIn("adaptive_mass_coverage", metadata)

    def test_analysis_writes_cache_and_reuses_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            first_predictor = OracleFakePredictor()
            report = analyze_records(
                [sample_record()], first_predictor, output, DensePromptConfig(10.0, 1.0),
                ShapeRouterConfig(name="loose"), AdaptiveConfig(10.0, 0.55, 0, 0),
            )
            self.assertEqual(report["scope"], "defect_calibration_only")
            self.assertTrue((output / "oracle_report.json").exists())
            self.assertTrue((output / "candidate_cache" / "sample.png.npz").exists())
            second_predictor = OracleFakePredictor()
            analyze_records(
                [sample_record()], second_predictor, output, DensePromptConfig(10.0, 1.0),
                ShapeRouterConfig(name="loose"), AdaptiveConfig(10.0, 0.55, 0, 0),
            )
            self.assertEqual(second_predictor.set_image_calls, 0)
            self.assertEqual(second_predictor.predict_calls, 0)


if __name__ == "__main__":
    unittest.main()
