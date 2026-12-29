"""Small synthetic archives and ASV protocols. No speech downloads required."""
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
import soundfile as sf

from experiments.telephony.generate_protocols import (
    CONDITIONS, ITW_FOLDER, dataset, itw_rows, make_views, validate, write_manifests,
)


def wav(x=None, rate=16000):
    f = io.BytesIO()
    if x is None:
        x = np.linspace(-0.5, 0.5, 801)
    sf.write(f, x, rate, format="WAV", subtype="FLOAT")
    f.seek(0)
    return f


def itw_fixture(*, missing=False, duplicate=False):
    buf = io.BytesIO()
    meta = ["file,speaker,label"]
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(8):
            label = "bona-fide" if i % 2 == 0 else "spoof"
            meta.append(f"{i}.wav,s{i // 2},{label}")
            if not (missing and i == 7):
                z.writestr(ITW_FOLDER + f"{i}.wav", wav().read())
        if duplicate:
            meta.append(meta[-1])
        z.writestr(ITW_FOLDER + "meta.csv", "\n".join(meta))
    buf.seek(0)
    return buf


class ProtocolTests(unittest.TestCase):
    def test_itw_speaker_split_precedes_pilot_selection(self):
        args = SimpleNamespace(itw=itw_fixture(), seed=42, limit=None)
        with dataset(args) as (rows, source):
            self.assertEqual(len(rows), 8)
            self.assertEqual([r["Label"] for r in rows], ["real", "fake"] * 4)
            speakers = [{r["Speaker"] for r in rows if r["Proportion"] == split}
                        for split in ("train", "valid", "test")]
            self.assertEqual([len(s) for s in speakers], [1, 1, 2])
            self.assertEqual(len(set.union(*speakers)), 4)
            self.assertEqual(sf.info(source(rows[0])).frames, 801)
        with zipfile.ZipFile(itw_fixture()) as z:
            self.assertEqual(list(itw_rows(z, 42, 5)), rows[:5])
            for limit in (0, 9):
                with self.assertRaises(ValueError):
                    list(itw_rows(z, 42, limit))

    def test_reject_corrupt_or_unpaired_metadata(self):
        for archive in (itw_fixture(missing=True), itw_fixture(duplicate=True)):
            with zipfile.ZipFile(archive) as z, self.assertRaises(ValueError):
                list(itw_rows(z, 42, None))
        with zipfile.ZipFile(itw_fixture()) as z:
            rows = list(itw_rows(z, 42, None))
        other = next(r for r in rows if r["Proportion"] != rows[0]["Proportion"])
        for field in ("Speaker", "ID", "Path"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate([dict(rows[0], **{field: other[field]})] + rows[1:])
        with self.assertRaises(ValueError):
            validate([dict(r, Label="fake") if r["Proportion"] == "test" else r
                      for r in rows])

    def test_asv_and_paired_manifests(self):
        with TemporaryDirectory() as d:
            root = Path(d) / "audio"
            root.mkdir()
            (Path(d) / "LA_T_1000000.wav").write_bytes(wav().read())
            csv_path = root / "asv.csv"
            args = SimpleNamespace(itw=None, limit=None, audio_root=root, asv_csv=csv_path)
            lines = ["ID,Label,Path,Speaker,Attack,Proportion"]
            for letter, split in (("T", "train"), ("D", "valid"), ("E", "test")):
                for i, label in enumerate(("real", "fake")):
                    stem = f"LA_{letter}_{1000000 + i}"
                    (root / f"{stem}.wav").write_bytes(wav().read())
                    attack = "-" if i == 0 else "A07" if split == "test" else "A01"
                    lines.append(f"ASV19LA-{stem},{label},$ROOT/{stem}.wav,s{letter},{attack},{split}")
            csv_path.write_text("\n".join(lines))
            folder = root / "manifests"
            with dataset(args) as (rows, source):
                self.assertEqual(len(rows), 6)
                self.assertEqual(make_views(source(rows[0]), rows[0], 42).shape, (2, 801))
                write_manifests(rows, folder)
            expected = set()
            for split in ("train", "valid", "test"):
                subset = [r for r in rows if r["Proportion"] == split]
                for cond in CONDITIONS if split == "test" else ("clean", "band8"):
                    path = folder / f"{split}_{cond}.csv"
                    expected.add(path)
                    with path.open(newline="") as f:
                        self.assertEqual(list(csv.DictReader(f)),
                                         [dict(r, Condition=cond) for r in subset])
            self.assertEqual(set(folder.glob("*.csv")), expected)

            for bad in (lines[1].replace("train", "valid"),
                        lines[1].replace("$ROOT/", "$ROOT/../"),
                        lines[1].replace("$ROOT/", "")):
                csv_path.write_text("\n".join([lines[0], bad] + lines[2:]))
                with self.assertRaises(ValueError), dataset(args):
                    pass

    def test_signal_validation_and_shared_gain(self):
        row = dict(ID="fixture", Proportion="valid")
        for audio in (wav(rate=8000), wav(np.ones((800, 2))),
                      wav(np.ones(399)), wav(np.full(400, np.nan))):
            with self.assertRaises(ValueError):
                make_views(audio, row, 42)
        x = np.linspace(-1, 1, 801)
        np.testing.assert_array_equal(make_views(wav(x * 2), row, 42),
                                      make_views(wav(x), row, 42))


if __name__ == "__main__":
    unittest.main()
