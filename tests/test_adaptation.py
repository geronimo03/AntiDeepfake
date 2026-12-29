"""Analytic checks for the head ablation using synthetic embeddings."""
import unittest

import numpy as np

from experiments.telephony.adaptation import fit_head


class HeadTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([1, 0, 0, 0])
        self.clean = np.zeros((len(self.y), 1024))
        self.clean[:, 0] = 2 * self.y - 1
        self.band = np.roll(self.clean, 1, axis=1)
        self.views = {"clean": self.clean, "band8": self.band}
        self.init = np.zeros(1025)
        self.init[99] = 2.0

    def test_balanced_loss_and_pretrained_anchor(self):
        w = fit_head(self.views, self.y, self.init, augment=False)
        # Symmetric scores: optimum obeys w = sigmoid(-w), even with 3:1 counts.
        self.assertAlmostEqual(w[0], 1 / (1 + np.exp(w[0])), places=6)
        self.assertAlmostEqual(w[-1], 0)
        self.assertEqual(w[99], 2)  # unused dimension remains at pretrained value
        self.assertEqual(w[1], 0)   # no exposure to band8
        self.assertEqual(self.init[0], 0)

    def test_augmentation_splits_weight_and_is_deterministic(self):
        w = fit_head(self.views, self.y, self.init, augment=True)
        self.assertAlmostEqual(w[0], w[1])
        self.assertAlmostEqual(w[0], 0.5 / (1 + np.exp(w[0])), places=6)
        np.testing.assert_array_equal(w, fit_head(self.views, self.y, self.init, augment=True))
        duplicate = {"clean": self.clean, "band8": self.clean}
        np.testing.assert_allclose(
            fit_head(duplicate, self.y, self.init, augment=True),
            fit_head(duplicate, self.y, self.init, augment=False), atol=1e-10,
        )

    def test_bias_is_regularized(self):
        self.init[-1] = 1.0
        w = fit_head({"clean": self.clean * 0}, self.y, self.init, augment=False)
        self.assertAlmostEqual(w[-1] - 1 + 1 / (1 + np.exp(-w[-1])) - 0.5, 0, places=6)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_head(self.views, self.y, self.init, augment="False")
        for y in (np.zeros(4), np.array([0, 1, 2, 0]), self.y[:, None], self.y[:2]):
            with self.assertRaises(ValueError):
                fit_head(self.views, y, self.init, augment=True)
        for x in (self.band[:, :42], self.band[:3], np.full_like(self.band, np.inf)):
            with self.assertRaises(ValueError):
                fit_head(dict(self.views, band8=x), self.y, self.init, augment=True)
        with self.assertRaises(ValueError):
            fit_head({"clean": self.clean}, self.y, self.init, augment=True)
        with self.assertRaises(ValueError):
            fit_head(self.views, self.y, self.init[:-1], augment=True)


if __name__ == "__main__":
    unittest.main()
