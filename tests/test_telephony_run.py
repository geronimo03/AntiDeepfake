"""Offline end-to-end test with an explicit stand-in encoder and synthetic waves."""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from experiments.telephony.channel_simulator import CONDITIONS
from experiments.telephony.extract import load_model
from experiments.telephony.run import parse_args, run
from experiments.telephony.plot import plot


def write_fixture(path):
    meta = ["file,speaker,label"]
    with zipfile.ZipFile(path, "w") as z:
        for i in range(8):
            label = "spoof" if i % 2 else "bona-fide"
            meta.append(f"{i}.wav,s{i // 2},{label}")
            x = np.sin(np.linspace(0, (i + 1) * 50, 1100))
            buf = io.BytesIO()
            sf.write(buf, x, 16000, format="WAV")
            z.writestr(f"release_in_the_wild/{i}.wav", buf.getvalue())
        z.writestr("release_in_the_wild/meta.csv", "\n".join(meta))


class StubEncoder:
    def __init__(self, root):
        self.root = root
        self.calls = 0

    def analysis(self, audio):
        # Eight clips, two views per train/valid clip, eight per test clip.
        assert audio.shape[-1] == 800
        assert torch.allclose(audio.mean(-1), torch.zeros(len(audio)), atol=1e-5)
        if self.calls >= 8:
            assert (self.root / "thresholds.json").is_file()
        self.calls += len(audio)
        features = torch.zeros((len(audio), 1024))
        features[:, 0] = audio[:, 0]
        return torch.stack([-audio[:, 0], audio[:, 0]], dim=1), features


class RunnerTests(unittest.TestCase):
    def test_pipeline_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive, out = root / "tiny.zip", root / "out"
            write_fixture(archive)
            args = parse_args(["--itw", str(archive), "--out", str(out), "--checkpoint", "dummy",
                               "--bootstrap", "50", "--batch-size", "3", "--max-seconds", "0.05"])
            model = StubEncoder(out)
            weights = np.zeros(1025)
            weights[0] = 2.0
            with patch("experiments.telephony.run.load_model", return_value=(model, weights)):
                run(args)
                self.assertEqual(model.calls, 40)
                snapshot = {f: f.read_bytes() for f in (out / "results").rglob("*.csv")}
                run(args)
                self.assertEqual(model.calls, 40)
                self.assertEqual(snapshot, {p: p.read_bytes() for p in snapshot})
                thresholds = json.loads((out / "thresholds.json").read_text())
                self.assertEqual(set(thresholds),
                                 {"clean_head", "augmented_head", "frozen", "recalibrated"})
                for name, cut in thresholds.items():
                    with (out / "results" / name / "metrics.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual([r["condition"] for r in rows], list(CONDITIONS))
                    self.assertEqual({float(r["threshold"]) for r in rows}, {cut})
                    self.assertEqual({(r["n_real"], r["n_fake"]) for r in rows}, {("2", "2")})
                with (out / "results" / "systems.csv").open() as f:
                    pairs = list(csv.DictReader(f))
                self.assertEqual(len(pairs), len(CONDITIONS) * 3 * 2)
                for r in pairs:
                    self.assertEqual(float(r["delta"]),
                                     (int(r["worsened"]) - int(r["improved"])) / int(r["n"]))
                graph = out / "results" / "frozen"
                plot(graph)
                self.assertIn("<svg", (graph / "changes.svg").read_text())
                args.max_seconds = .035
                with self.assertRaisesRegex(ValueError, "configuration changed"):
                    run(args)
                args.max_seconds = .05
                path = next((out / "cache").glob("*.npz"))
                np.savez(path, key="stale")
                with self.assertRaisesRegex(ValueError, "Different views"):
                    run(args)

    def test_reject_unpinned_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            path.write_bytes(b"not a real checkpoint")
            with self.assertRaisesRegex(ValueError, "pinned"):
                load_model(path, "cpu")


if __name__ == "__main__":
    unittest.main()
