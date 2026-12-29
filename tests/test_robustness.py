"""Known-answer checks using fabricated logits, never detector results."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.telephony.evaluate_robustness import (
    _curve, _interval, evaluate, fit_threshold,
)


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.data = self.out / "manifests"
        self.scores = self.out / "scores"
        self.data.mkdir()
        self.scores.mkdir()
        self.add("valid_clean", [5, 4, 2, -1])
        self.add("test_clean", [10, 1, 6, 2])
        self.add("test_band8", [0, 3, 1, 0])
        self.add("test_mulaw", [1, 1, 0, 5])

    def add(self, name, scores):
        split = name.split("_")[0]
        rows = [(split + str(i), "real" if i < 2 else "fake", f"{split}-spk{i % 2}",
                 "-" if i < 2 else f"A{i}", split) for i in range(4)]
        write(self.data / (name + ".csv"), "ID,Label,Speaker,Attack,Proportion", rows)
        # Reverse score order to catch accidental positional joins.
        pairs = [(r[0], [1000, 1000 + s], int(r[1] == "real"))
                 for r, s in zip(rows, scores)]
        write(self.scores / (name + ".csv"), "ID,Score,Label", reversed(pairs))

    def run_eval(self, **kwargs):
        return evaluate(self.data, self.scores, self.out, ["clean", "mulaw", "band8"],
                        **kwargs)

    def test_frozen_operating_point_and_paired_flips(self):
        self.assertEqual(self.run_eval(), 3)
        rows = {r["condition"]: r for r in read(self.out / "metrics.csv")}
        self.assertEqual({float(r["threshold"]) for r in rows.values()}, {3})
        self.assertEqual(float(rows["clean"]["false_alarm"]), 0.5)
        self.assertEqual(float(rows["clean"]["miss"]), 0.5)
        self.assertEqual(float(rows["band8"]["false_alarm"]), 0.5)  # 3 counts as real
        self.assertEqual(float(rows["band8"]["miss"]), 0)
        pairs = {(r["reference"], r["condition"], r["metric"]): r
                 for r in read(self.out / "paired.csv")}
        fa = pairs["clean", "band8", "false_alarm"]
        self.assertEqual((fa["worsened"], fa["improved"]), ("1", "1"))
        self.assertEqual(float(fa["delta"]), 0)
        self.assertEqual(float(pairs["clean", "band8", "miss"]["delta"]), -0.5)
        self.assertEqual(float(pairs["band8", "mulaw", "miss"]["delta"]), 0.5)
        rates = {(r["condition"], r["attack"]): float(r["miss"])
                 for r in read(self.out / "per_attack.csv")}
        self.assertEqual([rates["clean", a] for a in ("A2", "A3")], [1, 0])

    def test_speaker_sensitivity_and_absent_attack_ids(self):
        speakers = ["A", "A", "B", "C", "D", "D"]
        rows = [(str(i), "real" if i < 4 else "fake", s, "-")
                for i, s in enumerate(speakers)]
        write(self.data / "test_clean.csv", "ID,Label,Speaker,Attack", rows)
        write(self.scores / "test_clean.csv", "ID,Score,Label",
              [(str(i), [0, score], int(i < 4)) for i, score in enumerate([1, 2, 5, 2, 5, 1])])
        evaluate(self.data, self.scores, self.out, ["clean"])
        self.assertEqual((self.out / "per_attack.csv").read_text().splitlines(),
                         ["condition,attack,n_fake,miss"])
        fa, miss = read(self.out / "by_speaker.csv")
        self.assertEqual(set(fa), {"condition", "metric", "n_speakers", "largest_speaker_n",
                                   "macro_rate", "loo_rate_min", "loo_rate_max"})
        self.assertEqual((fa["metric"], fa["n_speakers"], fa["largest_speaker_n"]),
                         ("false_alarm", "3", "2"))
        self.assertAlmostEqual(float(fa["macro_rate"]), 2 / 3)
        self.assertEqual((float(fa["loo_rate_min"]), float(fa["loo_rate_max"])), (0.5, 1))
        self.assertEqual((miss["metric"], miss["n_speakers"], float(miss["macro_rate"])),
                         ("miss", "1", 0.5))
        self.assertEqual((miss["loo_rate_min"], miss["loo_rate_max"]), ("", ""))

    def test_reject_development_speaker_on_test(self):
        path = self.data / "valid_clean.csv"
        path.write_text(path.read_text().replace("valid-spk0", "test-spk0 "))
        with self.assertRaisesRegex(ValueError, "speakers overlap"):
            self.run_eval(threshold=3)

    def test_development_recalibration_and_override(self):
        self.add("valid_band8", [2, 1, -1, -2])
        cut = fit_threshold(self.data, self.scores, "band8")
        self.assertEqual(cut, 0)
        (self.scores / "valid_clean.csv").unlink()
        self.assertEqual(self.run_eval(threshold=cut, bootstrap=0), cut)
        self.assertTrue(all(r["ci_low"] == "" for r in read(self.out / "paired.csv")))
        path = self.data / "valid_band8.csv"
        path.write_text(path.read_text().replace("spk0", "other"))
        with self.assertRaises(ValueError):
            fit_threshold(self.data, self.scores, "band8")

    def test_reject_corrupt_inputs(self):
        for folder, name, old, new in [
            (self.data, "valid_clean", "valid0", "test0"),
            (self.data, "test_band8", "A3", "A2"),
            (self.data, "test_band8", "test0", "test1"),
            (self.scores, "test_band8", "test0", "test1"),
            (self.scores, "test_band8", "test0", "test5"),
            (self.scores, "test_band8", "1003]", "NaN]"),
            (self.scores, "test_band8", '1003]",1', '1003]",0'),
        ]:
            with self.subTest(folder=folder, name=name, old=old, new=new):
                path = folder / (name + ".csv")
                original = path.read_text()
                self.assertIn(old, original)
                path.write_text(original.replace(old, new))
                with self.assertRaises(ValueError):
                    self.run_eval()
                path.write_text(original)
        path = self.scores / "test_clean.csv"
        path.write_text(path.read_text().splitlines(keepends=True)[0])
        with self.assertRaises(ValueError):
            self.run_eval()

    def test_grouped_roc(self):
        labels = np.array([True, True, False, False])
        for scores, expected in [([2, 2, 1, 1], (0, 1)), ([2, 2, 2, 2], (0.5, 0.5)),
                                 ([1, 1, 2, 2], (1, 0)), ([3, 2, 2, 1], (0.25, 0.875))]:
            with self.subTest(scores=scores):
                self.assertEqual(_curve(labels, np.array(scores))[:2], expected)

    def test_nearest_observed_point_tie_favors_genuine_speech(self):
        # The middle tie group straddles EER. Either side has a gap of 2/3.
        labels = np.array([True] * 3 + [False] * 3)
        margins = np.array([1, 2, 2, 2, 2, 3])
        self.assertEqual(_curve(labels, margins)[2], 1.5)

    def test_bootstrap_resamples_whole_speakers(self):
        # Both speakers have one gain and one loss. Every cluster draw nets zero.
        self.assertEqual(tuple(_interval(["a", "a", "b", "b"], [1, -1, 1, -1], 500, 7)),
                         (0, 0))
        self.assertEqual(_interval(["a", "a"], [1, -1], 500, 7), (None, None))


if __name__ == "__main__":
    unittest.main()
