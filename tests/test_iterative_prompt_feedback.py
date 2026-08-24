import unittest

import numpy as np

from sam_feedback.iterative_prompt_feedback import (
    FeedbackConfig,
    choose_feedback_type,
    generate_red_core_prompt,
    mismatch_scores,
    normalize_heatmap,
    select_feedback_point,
    smooth_heatmap,
)


class PromptFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.config = FeedbackConfig(
            smooth_radius=1,
            red_core_high_percentile=99,
            red_core_low_percentile=90,
            box_margin=2,
            morphology_radius=1,
        )
        yy, xx = np.mgrid[:64, :64]
        self.heatmap = np.exp(-((xx - 32) ** 2 + (yy - 30) ** 2) / 50).astype(np.float32)

    def test_red_core_contains_peak_and_tight_box(self):
        smoothed = smooth_heatmap(normalize_heatmap(self.heatmap), 1)
        box, seed, core = generate_red_core_prompt(smoothed, self.config)
        self.assertTrue(core[seed[1], seed[0]])
        self.assertLess(box[2] - box[0], 32)
        self.assertLess(box[3] - box[1], 32)

    def test_missing_anomaly_requests_positive_point(self):
        smoothed = smooth_heatmap(normalize_heatmap(self.heatmap), 1)
        box = np.array([20, 18, 44, 42], dtype=np.float32)
        mask = np.zeros_like(smoothed, dtype=bool)
        under, over, _, _ = mismatch_scores(mask, smoothed, box, self.config)
        self.assertEqual(choose_feedback_type(under, over, self.config), "positive")
        point = select_feedback_point("positive", mask, smoothed, box, self.config)
        self.assertIsNotNone(point)
        self.assertLess(abs(point[0] - 32), 3)

    def test_low_score_region_inside_mask_requests_negative_point(self):
        smoothed = smooth_heatmap(normalize_heatmap(self.heatmap), 1)
        box = np.array([20, 18, 44, 42], dtype=np.float32)
        mask = np.zeros_like(smoothed, dtype=bool)
        mask[18:43, 20:45] = True
        under, over, _, _ = mismatch_scores(mask, smoothed, box, self.config)
        self.assertEqual(choose_feedback_type(under, over, self.config), "negative")
        point = select_feedback_point("negative", mask, smoothed, box, self.config)
        self.assertIsNotNone(point)


if __name__ == "__main__":
    unittest.main()
