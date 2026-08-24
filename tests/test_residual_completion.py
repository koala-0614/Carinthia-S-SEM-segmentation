import unittest

import numpy as np

from training_free.residual_completion import ResidualGate, complete_with_residuals, component_passes, residual_components


class ResidualCompletionTest(unittest.TestCase):
    def gate(self):
        return ResidualGate("test", 0.2, 0.3, 0.1, 0.1, 0.01, 0.01, 5.0)

    def test_completion_never_removes_tight_mask(self):
        tight = np.zeros((32, 32), bool)
        tight[10:20, 10:20] = True
        adaptive = tight.copy()
        adaptive[8:22, 8:22] = True
        score = np.zeros((32, 32), np.float32)
        score[8:22, 8:22] = 12
        result, metadata = complete_with_residuals(tight, adaptive, score, self.gate())
        self.assertTrue(np.all(result[tight]))
        self.assertGreater(result.sum(), tight.sum())
        self.assertEqual(metadata["residual_components_added"], 1.0)

    def test_low_score_contamination_rejects_component(self):
        features = {
            "parent_overlap_fraction": 0.5, "mean_distance": 0.0,
            "outside_area_fraction": 0.01, "low_contamination": 0.5,
            "core_fraction": 0.2, "mean_score": 8.0,
        }
        self.assertFalse(component_passes(features, self.gate()))

    def test_empty_and_normal_masks_stay_empty(self):
        empty = np.zeros((24, 24), bool)
        score = np.zeros((24, 24), np.float32)
        result, metadata = complete_with_residuals(empty, empty, score, self.gate())
        self.assertFalse(result.any())
        self.assertEqual(metadata["residual_components_considered"], 0.0)

    def test_component_features_are_gt_free_and_finite(self):
        tight = np.zeros((20, 20), bool)
        tight[8:12, 8:12] = True
        adaptive = tight.copy()
        adaptive[6:14, 6:14] = True
        score = adaptive.astype(np.float32) * 12
        components = residual_components(tight, adaptive, score)
        self.assertEqual(len(components), 1)
        _, features = components[0]
        self.assertTrue(all(np.isfinite(value) for value in features.values()))
        self.assertFalse(any("target" in key or "iou" in key or "label" in key for key in features))


if __name__ == "__main__":
    unittest.main()
