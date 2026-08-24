import unittest

import numpy as np

from training_free.run_heatmap_oracle import best_threshold_iou


class HeatmapOracleTest(unittest.TestCase):
    def test_finds_exact_best_threshold(self):
        score = np.asarray([[9.0, 8.0], [2.0, 1.0]], np.float32)
        target = np.asarray([[True, True], [False, False]])
        result = best_threshold_iou(score, target)
        self.assertEqual(result["threshold"], 8.0)
        self.assertEqual(result["iou"], 1.0)

    def test_equal_scores_cannot_be_split_by_threshold(self):
        score = np.asarray([[5.0, 5.0], [1.0, 0.0]], np.float32)
        target = np.asarray([[True, False], [False, False]])
        result = best_threshold_iou(score, target)
        self.assertEqual(result["threshold"], 5.0)
        self.assertEqual(result["iou"], 0.5)
        self.assertEqual(result["predicted_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()
