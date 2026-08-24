import unittest

import numpy as np

from training_free.build_final_report import object_measurements, svg_bar_chart


class FinalReportTest(unittest.TestCase):
    def test_object_measurements_for_rectangle(self):
        mask = np.zeros((20, 30), bool)
        mask[5:15, 8:20] = True
        values = object_measurements(mask)
        self.assertEqual(values["area"], 120.0)
        self.assertAlmostEqual(values["centroid"][0], 13.5)
        self.assertAlmostEqual(values["centroid"][1], 9.5)
        self.assertEqual(values["components"], 1)
        self.assertGreaterEqual(values["major"], values["minor"])

    def test_svg_chart_escapes_labels_and_uses_dedicated_grid_class(self):
        chart = svg_bar_chart([("A&B", 0.5, "#fff", False)])
        self.assertIn("A&amp;B", chart)
        self.assertIn('class="chart-grid"', chart)
        self.assertNotIn('class="grid"', chart)


if __name__ == "__main__":
    unittest.main()
