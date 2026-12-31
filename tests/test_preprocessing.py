"""Focused unit tests for target mapping and leakage-safe feature selection."""
import unittest

import pandas as pd

from src.preprocessing import (
    EXCLUDED_PREDICTORS, build_features_and_target, grade_to_category
)


class GradeCategoryTests(unittest.TestCase):
    def test_category_boundaries(self):
        expected = {
            0: "At Risk", 4: "At Risk",
            5: "Poor", 9: "Poor",
            10: "Average", 12: "Average",
            13: "Good", 15: "Good",
            16: "Excellent", 20: "Excellent",
        }
        for score, category in expected.items():
            with self.subTest(score=score):
                self.assertEqual(grade_to_category(score), category)

    def test_out_of_range_grade_is_rejected(self):
        for score in (-1, 21):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    grade_to_category(score)


class FeatureSelectionTests(unittest.TestCase):
    def test_post_prediction_fields_are_excluded(self):
        frame = pd.DataFrame({
            "G1": [8, 12, 16, 5, 10],
            "G2": [9, 13, 17, 6, 11],
            "G3": [7, 14, 18, 4, 12],
            "absences": [2, 0, 1, 7, 3],
            "studytime": [2, 3, 2, 1, 2],
        })
        X, y = build_features_and_target(frame)
        for column in EXCLUDED_PREDICTORS:
            self.assertNotIn(column, X.columns)
        self.assertIn("G1", X.columns)
        self.assertEqual(len(X), len(y))
        self.assertEqual(y.iloc[0], "Poor")


if __name__ == "__main__":
    unittest.main()
