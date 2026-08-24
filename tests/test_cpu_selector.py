import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from training_free.cpu_selector import (
    FEATURE_NAMES,
    deterministic_label_folds,
    extract_selector_features,
    oof_predictions,
    passes_retention,
)
from training_free.pipeline import AdaptiveConfig, DensePromptConfig, ShapeRouterConfig
from training_free.run_cpu_selector import model_factory


class MeanRegressor:
    def fit(self, features, target):
        self.value = float(np.mean(target))
        return self

    def predict(self, features):
        return np.full(len(features), self.value)


class CpuSelectorTest(unittest.TestCase):
    def configs(self):
        return (
            DensePromptConfig(threshold=10.0, temperature=1.0),
            ShapeRouterConfig(name="loose"),
            AdaptiveConfig(high_threshold=10.0, low_high_ratio=0.55, closing_radius=8, min_component_area=0),
        )

    def test_feature_schema_is_identical_and_gt_free(self):
        image = np.zeros((48, 64), np.uint8)
        image[15:35, 18:44] = 200
        score = np.zeros_like(image, dtype=np.float32)
        score[16:34, 20:42] = 12.0
        tight = score >= 10
        adaptive = np.zeros_like(tight)
        adaptive[14:36, 18:45] = True
        dense, router, config = self.configs()
        first = extract_selector_features(image, score, tight, adaptive, 0.8, dense, router, config)
        second = extract_selector_features(image.copy(), score.copy(), tight.copy(), adaptive.copy(), 0.8, dense, router, config)
        self.assertEqual(tuple(first), FEATURE_NAMES)
        self.assertEqual(first, second)
        self.assertFalse(any("target" in name or "label" in name or "iou_gain" in name for name in FEATURE_NAMES))

    def test_empty_normal_features_are_finite(self):
        image = np.zeros((32, 32), np.uint8)
        score = np.zeros((32, 32), np.float32)
        dense, router, config = self.configs()
        values = extract_selector_features(
            image, score, np.zeros_like(image, bool), np.zeros_like(image, bool), None,
            dense, router, config,
        )
        self.assertTrue(all(np.isfinite(value) for value in values.values()))
        self.assertEqual(values["tight_sam_quality_missing"], 1.0)
        self.assertEqual(values["residual_component_count"], 0.0)

    def test_folds_are_deterministic_and_rare_labels_are_assigned(self):
        labels = np.asarray([1] * 11 + [2] * 2 + [3] * 30 + [4] * 8 + [5])
        first = deterministic_label_folds(labels, seed=42)
        second = deterministic_label_folds(labels, seed=42)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all((0 <= first) & (first < 5)))
        self.assertEqual(len(np.unique(first[labels == 2])), 2)

    def test_oof_prediction_never_uses_validation_target(self):
        features = np.arange(10, dtype=float)[:, None]
        target = np.arange(10, dtype=float)
        folds = np.arange(10) % 5
        predicted = oof_predictions(features, target, folds, MeanRegressor, classification=False)
        for fold in range(5):
            expected = target[folds != fold].mean()
            np.testing.assert_allclose(predicted[folds == fold], expected)

    def test_retention_requires_both_metrics_and_reliable_labels(self):
        baseline = {
            "objective": 0.6, "mean_iou": 0.6,
            "by_label": {str(label): {"mean_iou": 0.5} for label in range(1, 6)},
        }
        good = {
            "objective": 0.61, "mean_iou": 0.61,
            "by_label": {str(label): {"mean_iou": 0.49} for label in range(1, 6)},
        }
        bad = {**good, "by_label": {**good["by_label"], "3": {"mean_iou": 0.47}}}
        self.assertTrue(passes_retention(good, baseline))
        self.assertFalse(passes_retention(bad, baseline))

    def test_model_serialization_preserves_scores(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(40, len(FEATURE_NAMES)))
        target = (features[:, 0] > 0).astype(int)
        model = model_factory("logistic_positive_gain", 42).fit(features, target)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_allclose(model.predict_proba(features), restored.predict_proba(features))


if __name__ == "__main__":
    unittest.main()
