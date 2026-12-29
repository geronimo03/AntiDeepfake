"""Signal-level checks independent of the detector and ASVspoof."""

import importlib.util
import unittest

import numpy as np
from scipy.signal import resample_poly

from experiments.telephony.channel_simulator import CONDITIONS, _g711, transform


HAS_CODEC = importlib.util.find_spec("audioop") is not None


class TestChannels(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(16001) / 16000
        self.x = (0.25 * np.sin(2 * np.pi * 1000 * self.t)).astype(np.float32)

    def test_alignment_and_input_integrity(self):
        before = self.x.copy()
        for condition in CONDITIONS:
            if condition in ("alaw", "mulaw") and not HAS_CODEC:
                continue
            for x in (self.x, self.x[:-1]):
                with self.subTest(condition=condition, size=x.size):
                    y = transform(x, condition)
                    self.assertEqual(y.shape, x.shape)
                    self.assertTrue(np.isfinite(y).all())
                    self.assertGreater(np.corrcoef(x, y)[0, 1], 0.9)
        np.testing.assert_array_equal(before, self.x)
        np.testing.assert_array_equal(before, transform(self.x, "clean"))

    def test_bandwidth_and_antialiasing(self):
        low = transform(self.x, "band8")[100:-100]
        high = transform(np.sin(2 * np.pi * 6000 * self.t), "band8")[100:-100]
        np.testing.assert_allclose(low, self.x[100:-100], atol=0.002)
        self.assertLess(np.max(np.abs(high)), 0.002)

    @unittest.skipUnless(HAS_CODEC, "Install audioop-lts on Python >=3.13 for G.711")
    def test_g711_round_trip(self):
        # PCM16 reference points checked with FFmpeg 7.1, away from
        # ambiguous quantizer boundaries. Last two inputs test saturation.
        pcm = np.array([0, 1000, -1000, 10000, -10000, 36000, -36000]) / 32768
        for law, reference in (
            ("mulaw", [0, 988, -988, 9852, -9852, 32124, -32124]),
            ("alaw", [8, 1008, -1008, 9984, -9984, 32256, -32256]),
        ):
            with self.subTest(law=law):
                np.testing.assert_array_equal(_g711(pcm, law) * 32768, reference)
                down = resample_poly(self.x.astype(float), 1, 2)
                expected = resample_poly(_g711(down, law), 2, 1)[:self.x.size]
                np.testing.assert_allclose(transform(self.x, law), expected, atol=1e-7)

    def test_noise_pairing_and_snr(self):
        for prefix, base in (("", "clean"), ("band8_", "band8")):
            signal = transform(self.x, base)
            residuals = []
            for db in (10, 20):
                condition = f"{prefix}snr{db}"
                y = transform(self.x, condition, seed=7)
                np.testing.assert_array_equal(y, transform(self.x, condition, seed=7))
                self.assertFalse(np.array_equal(y, transform(self.x, condition, seed=8)))
                noise = y - signal
                snr = 10 * np.log10(np.mean(signal ** 2) / np.mean(noise ** 2))
                self.assertAlmostEqual(float(snr), db, places=4)
                residuals.append(noise)
            np.testing.assert_allclose(residuals[0], residuals[1] * np.sqrt(10), atol=2e-7)

    def test_output_not_clipped(self):
        self.assertGreater(transform(np.ones(1000), "snr10").max(), 1.0)

    def test_reject_invalid_inputs(self):
        for bad in (np.zeros(0), np.ones((2, 100)), np.array([1]), np.array([1.1]),
                    np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                transform(bad, "clean")
        with self.assertRaises(ValueError):
            transform(np.zeros(100), "band8_snr20")
        with self.assertRaises(ValueError):
            transform(self.x, "unexpected")


if __name__ == "__main__":
    unittest.main()
