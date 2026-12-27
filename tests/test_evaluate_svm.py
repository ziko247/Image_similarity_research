import unittest

import numpy as np

from evaluate_svm import class_penalty, precision_at, split_indices


class RetrievalTests(unittest.TestCase):
    def test_validation_and_test_are_excluded_from_training_and_gallery(self):
        labels = np.repeat(["avion", "moto", "tasse"], [14, 15, 16])
        validation, test, gallery = split_indices(labels)

        np.testing.assert_array_equal(np.sort(np.r_[validation, test, gallery]), np.arange(len(labels)))
        for category in np.unique(labels):
            self.assertEqual(sum(labels[validation] == category), 5)
            self.assertEqual(sum(labels[test] == category), 5)
            self.assertIn(category, labels[gallery])
        np.testing.assert_array_equal(split_indices(labels)[1], test)

    def test_penalty_follows_category_and_keeps_equal_margins_equal(self):
        margins = np.array([[2.0, -1.0, 0.5], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(
            class_penalty(margins, np.array([2, 0, 1, 0])),
            [[0.5, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        )

    def test_precision_counts_relevant_neighbors_and_breaks_ties_stably(self):
        distances = np.array([[0.1, 0.1, 0.2, 0.3]])
        gallery = np.array(["moto", "avion", "avion", "moto"])
        queries = np.array(["avion"])
        self.assertEqual(precision_at(distances, gallery, queries, 1), 0.0)
        self.assertAlmostEqual(precision_at(distances, gallery, queries, 3), 2 / 3)


if __name__ == "__main__":
    unittest.main()
