import unittest

import cv2
import numpy as np

from training_free.pipeline import DensePromptConfig, ShapeRouterConfig
from training_free.run_component_box_test import predict_tight_component_box


class FakePredictor:
    def __init__(self):
        self.shape = None
        self.set_image_calls = 0
        self.predict_calls = 0
        self.last = None

    def set_image(self, image):
        self.shape = image.shape[:2]
        self.set_image_calls += 1

    def predict(self, **kwargs):
        self.predict_calls += 1
        self.last = kwargs
        mask = cv2.resize(kwargs["mask_input"][0], (self.shape[1], self.shape[0])) > 0
        return mask[None], np.asarray([0.8], np.float32), kwargs["mask_input"]


class ComponentBoxTest(unittest.TestCase):
    def test_uses_one_embedding_one_decode_box_dense_and_no_points(self):
        score = np.zeros((64, 64), np.float32)
        score[20:40, 20:40] = 12.0
        predictor = FakePredictor()
        mask, metadata = predict_tight_component_box(
            {"image": np.zeros((64, 64), np.uint8), "score": score},
            predictor,
            DensePromptConfig(10.0, 1.0),
            ShapeRouterConfig(name="loose"),
        )
        self.assertTrue(mask.any())
        self.assertEqual(predictor.set_image_calls, 1)
        self.assertEqual(predictor.predict_calls, 1)
        self.assertIsNotNone(predictor.last["box"])
        self.assertIsNotNone(predictor.last["mask_input"])
        self.assertIsNone(predictor.last["point_coords"])
        self.assertIsNone(predictor.last["point_labels"])
        self.assertAlmostEqual(metadata["sam_predicted_iou"], 0.8, places=6)


if __name__ == "__main__":
    unittest.main()
