"""Small, deliberately constructed examples of each data rule. Run from any folder:
python -m unittest discover -s data_pipeline -p test_preprocessing.py -v
"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import build_cohort as cohort


class OralExamCases(unittest.TestCase):
    def test_none_moderate_severe_and_ineligible(self):
        rows = ["none", "moderate_al", "moderate_pd", "severe", "same_tooth", "absent", "incomplete"]
        fields = [f"OHX{tooth:02}{unit}{side}" for tooth in cohort.TEETH
                  for unit in ("LA", "PC") for side in cohort.INTERPROXIMAL_SITES]
        exam = pd.DataFrame(0., index=rows, columns=fields)
        exam["OHDPDSTS"] = 1
        exam.loc["moderate_al", ["OHX02LAD", "OHX03LAP"]] = 4
        exam.loc["moderate_pd", ["OHX02PCS", "OHX03PCA"]] = 5
        exam.loc["severe", ["OHX02LAD", "OHX03LAP"]] = 6
        exam.loc["severe", "OHX07PCD"] = 5
        # Two large attachment measurements on the SAME tooth count only once.
        exam.loc["same_tooth", ["OHX02LAD", "OHX02LAP"]] = 6
        exam.loc["same_tooth", "OHX02PCD"] = 5
        exam.loc["absent", fields] = 99
        exam.loc["incomplete", "OHDPDSTS"] = 2
        with patch.object(cohort, "person_table", return_value=exam):
            actual = cohort.periodontal_label(None, 2013)
        np.testing.assert_equal(actual.to_numpy(), [0, 1, 1, 2, 0, np.nan, np.nan])

    def test_28_teeth_edentulism_missing_and_implants(self):
        rows = ["all_natural", "none", "one_missing_site", "with_implant"]
        positions = [f"OHX{tooth:02}TC" for tooth in cohort.TEETH]
        exam = pd.DataFrame(2, index=rows, columns=positions)
        exam.loc["none", positions] = 4
        exam.loc["one_missing_site", "OHX02TC"] = 9
        exam.loc["with_implant", "OHX02TC"] = 3
        with patch.object(cohort, "person_table", return_value=exam):
            actual = cohort.tooth_count_label(None, 2013)
        np.testing.assert_equal(actual.to_numpy(), [28, 0, np.nan, 27])


class FoodLineCases(unittest.TestCase):
    def test_count_lines_and_distinct_groups(self):
        foods = pd.DataFrame({"SEQN": [21, 21, 21, 31],
                              "DR1ILINE": [1, 2, 3, 1],
                              "DR1IFDCD": [12345678, 14345444, 51234567, np.nan]})
        result = cohort.summarize_food_lines(foods)
        self.assertEqual(result.loc[21, "food_items"], 3)
        self.assertEqual(result.loc[21, "food_groups"], 2)
        self.assertTrue(np.isnan(result.loc[31, "food_groups"]))

    def test_duplicate_food_lines_stop_join(self):
        foods = pd.DataFrame({"SEQN": [21, 21], "DR1ILINE": [1, 1],
                              "DR1IFDCD": [12345678, 12345678]})
        with self.assertRaisesRegex(ValueError, "Repeated"):
            cohort.summarize_food_lines(foods)


if __name__ == "__main__":
    unittest.main()
