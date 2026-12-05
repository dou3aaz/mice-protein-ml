import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from commun import get_features, get_groups, get_regression_features
from from_scratch import NumpyLinearRegression


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "MouseID": ["1_1", "1_2", "2_1", "2_2"],
                "protein_a": [1.0, 2.0, 3.0, 4.0],
                "DYRK1A_N": [2.0, 4.0, 6.0, 8.0],
                "class": ["a", "a", "b", "b"],
                "Genotype": ["g", "g", "g", "g"],
                "Treatment": ["t", "t", "t", "t"],
                "Behavior": ["x", "x", "x", "x"],
            }
        )

    def test_label_columns_are_not_features(self):
        self.assertEqual(list(get_features(self.df).columns), ["protein_a", "DYRK1A_N"])
        self.assertEqual(list(get_regression_features(self.df).columns), ["protein_a"])

    def test_mouse_group_ids_are_extracted(self):
        self.assertEqual(list(get_groups(self.df)), ["1", "1", "2", "2"])

    def test_group_folds_do_not_split_a_mouse(self):
        groups = get_groups(self.df)
        for train_idx, test_idx in GroupKFold(n_splits=2).split(self.df, groups=groups):
            self.assertTrue(set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[test_idx])))

    def test_numpy_model_learns_a_simple_line(self):
        X = np.array([[1.0], [2.0], [3.0]])
        y = np.array([3.0, 5.0, 7.0])
        predictions = NumpyLinearRegression().fit(X, y).predict(X)
        np.testing.assert_allclose(predictions, y)


if __name__ == "__main__":
    unittest.main()
