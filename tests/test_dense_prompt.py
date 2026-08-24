import unittest

import cv2
import numpy as np

from training_free.pipeline import (
    DenseBoxPromptConfig,
    DensePromptConfig,
    ShapeRouterConfig,
    dense_heatmap_logits,
    dominant_component_geometry,
    heatmap_coverage_box,
    predict_dense_box_sam,
    predict_dense_sam,
    predict_shape_routed_sam,
    should_use_component_box,
)
from training_free.run_experiment import calibrate_dense_box_prompt, calibrate_dense_prompt, calibrate_shape_router


class DenseFakePredictor:
    def __init__(self):
        self.shape = None
        self.set_image_calls = 0
        self.predict_calls = 0
        self.last_prompt = None

    def set_image(self, image):
        self.set_image_calls += 1
        self.shape = image.shape[:2]

    def predict(
        self,
        point_coords=None,
        point_labels=None,
        box=None,
        mask_input=None,
        multimask_output=True,
        return_logits=False,
    ):
        self.predict_calls += 1
        self.last_prompt = {
            "point_coords": point_coords,
            "point_labels": point_labels,
            "box": box,
            "mask_input": mask_input,
            "multimask_output": multimask_output,
            "return_logits": return_logits,
        }
        mask = cv2.resize(mask_input[0], (self.shape[1], self.shape[0])) > 0
        return mask[None], np.ones(1, dtype=np.float32), mask_input


class DensePromptTest(unittest.TestCase):
    def test_logit_transform_shape_scale_and_zero_boundary(self):
        score = np.array(
            [[3.0, 5.0, 7.0], [3.0, 5.0, 7.0], [3.0, 5.0, 7.0]],
            dtype=np.float32,
        )
        logits = dense_heatmap_logits(score, DensePromptConfig(5.0, 2.0), output_size=3)
        self.assertEqual(logits.shape, (1, 3, 3))
        self.assertEqual(logits.dtype, np.float32)
        np.testing.assert_allclose(logits[0, 1], [-1.0, 0.0, 1.0])

    def test_temperature_must_be_positive(self):
        with self.assertRaises(ValueError):
            dense_heatmap_logits(np.zeros((3, 3), np.float32), DensePromptConfig(5.0, 0.0))

    def test_dense_only_uses_no_point_or_box(self):
        score = np.zeros((32, 32), np.float32)
        score[10:20, 10:20] = 8.0
        predictor = DenseFakePredictor()
        prediction = predict_dense_sam(
            predictor,
            np.zeros((32, 32, 3), np.uint8),
            score,
            DensePromptConfig(5.0, 1.0),
        )
        self.assertTrue(prediction.any())
        self.assertEqual(predictor.last_prompt["mask_input"].shape, (1, 256, 256))
        self.assertIsNone(predictor.last_prompt["point_coords"])
        self.assertIsNone(predictor.last_prompt["point_labels"])
        self.assertIsNone(predictor.last_prompt["box"])
        self.assertFalse(predictor.last_prompt["multimask_output"])

    def test_calibration_reuses_one_embedding_for_all_24_prompts(self):
        score = np.full((32, 32), 12.0, np.float32)
        record = {
            "score": score,
            "image": np.zeros((32, 32), np.uint8),
            "target": np.ones((32, 32), bool),
            "row": {"filename": "sample", "label": "3"},
        }
        predictor = DenseFakePredictor()
        result = calibrate_dense_prompt([record], predictor)
        self.assertIn("dense_prompt", result)
        self.assertEqual(predictor.set_image_calls, 1)
        self.assertEqual(predictor.predict_calls, 24)


    def test_coverage_box_unions_disconnected_regions_and_clamps_margin(self):
        score = np.zeros((32, 40), np.float32)
        score[1:3, 4:6] = 5.0
        score[25:28, 35:38] = 5.0
        box = heatmap_coverage_box(score, threshold=8.0, threshold_ratio=0.5, margin=8)
        np.testing.assert_array_equal(box, [0.0, 0.0, 39.0, 31.0])

    def test_dense_box_uses_no_points_and_one_coverage_box(self):
        score = np.zeros((32, 32), np.float32)
        score[10:20, 10:20] = 8.0
        predictor = DenseFakePredictor()
        prediction = predict_dense_box_sam(
            predictor,
            np.zeros((32, 32, 3), np.uint8),
            score,
            DenseBoxPromptConfig(5.0, 1.0),
        )
        self.assertTrue(prediction.any())
        self.assertIsNone(predictor.last_prompt["point_coords"])
        self.assertIsNone(predictor.last_prompt["point_labels"])
        np.testing.assert_array_equal(predictor.last_prompt["box"], [2.0, 2.0, 27.0, 27.0])
        self.assertEqual(predictor.last_prompt["mask_input"].shape, (1, 256, 256))
        self.assertFalse(predictor.last_prompt["multimask_output"])

    def test_dense_box_calibration_reuses_one_embedding_for_all_24_prompts(self):
        score = np.full((32, 32), 12.0, np.float32)
        record = {
            "score": score,
            "image": np.zeros((32, 32), np.uint8),
            "target": np.ones((32, 32), bool),
            "row": {"filename": "sample", "label": "3"},
        }
        predictor = DenseFakePredictor()
        result = calibrate_dense_box_prompt([record], predictor)
        self.assertIn("dense_box_prompt", result)
        self.assertEqual(result["dense_box_prompt"]["box_threshold_ratio"], 0.5)
        self.assertEqual(result["dense_box_prompt"]["box_margin"], 8)
        self.assertEqual(predictor.set_image_calls, 1)
        self.assertEqual(predictor.predict_calls, 24)

    def test_shape_features_route_compact_but_not_elongated_support(self):
        dense = DensePromptConfig(5.0, 1.0)
        router = ShapeRouterConfig()

        compact = np.zeros((64, 64), np.float32)
        compact[20:40, 20:40] = 8.0
        box, compact_features = dominant_component_geometry(compact, dense, router)
        np.testing.assert_array_equal(box, [12.0, 12.0, 47.0, 47.0])
        self.assertTrue(should_use_component_box(compact_features, router))

        elongated = np.zeros((64, 64), np.float32)
        elongated[30:33, 10:55] = 8.0
        _, elongated_features = dominant_component_geometry(elongated, dense, router)
        self.assertGreater(elongated_features["elongation"], router.maximum_elongation)
        self.assertFalse(should_use_component_box(elongated_features, router))

    def test_shape_router_sends_box_only_for_compact_support(self):
        image = np.zeros((64, 64, 3), np.uint8)
        dense = DensePromptConfig(5.0, 1.0)
        router = ShapeRouterConfig()

        compact = np.zeros((64, 64), np.float32)
        compact[20:40, 20:40] = 8.0
        compact_predictor = DenseFakePredictor()
        _, compact_metadata = predict_shape_routed_sam(
            compact_predictor, image, compact, dense, router
        )
        self.assertTrue(compact_metadata["used_box"])
        np.testing.assert_array_equal(
            compact_predictor.last_prompt["box"], [12.0, 12.0, 47.0, 47.0]
        )
        self.assertIsNone(compact_predictor.last_prompt["point_coords"])

        elongated = np.zeros((64, 64), np.float32)
        elongated[30:33, 10:55] = 8.0
        elongated_predictor = DenseFakePredictor()
        _, elongated_metadata = predict_shape_routed_sam(
            elongated_predictor, image, elongated, dense, router
        )
        self.assertFalse(elongated_metadata["used_box"])
        self.assertIsNone(elongated_predictor.last_prompt["box"])

    def test_shape_calibration_reuses_embedding_for_48_candidate_predictions(self):
        score = np.zeros((64, 64), np.float32)
        score[20:40, 20:40] = 12.0
        record = {
            "score": score,
            "image": np.zeros((64, 64), np.uint8),
            "target": score > 0,
            "row": {"filename": "sample", "label": "4"},
        }
        predictor = DenseFakePredictor()
        result = calibrate_shape_router([record], predictor)
        self.assertIn("shape_dense_prompt", result)
        self.assertIn("shape_router", result)
        self.assertIn("routed_fraction", result)
        self.assertEqual(predictor.set_image_calls, 1)
        self.assertEqual(predictor.predict_calls, 48)


if __name__ == "__main__":
    unittest.main()
