"""Check a reproduction against the published pilot, including paired failure identities."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(root):
    published = Path(__file__).resolve().parent
    config = json.loads((root / "run.json").read_text())
    expected = json.loads((published / "run.json").read_text())
    for k in ("protocol_sha256", "checkpoint_sha256", "max_seconds", "conditions", "seed"):
        if config[k] != expected[k]:
            raise ValueError(f"Pilot configuration differs at {k}")
    cuts = json.loads((root / "thresholds.json").read_text())
    for system, cut in cuts.items():
        metrics = read(root / "results" / system / "metrics.csv")
        original = read(published / "results" / system / "metrics.csv")
        for a, b in zip(metrics, original, strict=True):
            for name in ("condition", "n_real", "n_fake"):
                if a[name] != b[name]:
                    raise ValueError(f"{system}: unexpected {name}")
            for name in ("false_alarm", "miss", "roc_auc", "eer"):
                if not math.isclose(float(a[name]), float(b[name]), abs_tol=1e-9):
                    raise ValueError(f"{system}, {a['condition']}: {name} differs")
            if float(a["threshold"]) != cut:
                raise ValueError(f"{system}: inconsistent threshold")
    if set(cuts) != {"frozen", "recalibrated", "clean_head", "augmented_head"}:
        raise ValueError("Expected all four operating points")

    manifest = read(root / "manifests" / "test_clean.csv")
    speakers = {r["ID"]: r["Speaker"] for r in manifest}
    truth = {r["ID"]: r["Label"] == "real" for r in manifest}
    errors = {}
    for cond in config["conditions"]:
        scores = read(root / "scores" / "frozen" / f"test_{cond}.csv")
        if len(scores) != len(truth) or {r["ID"] for r in scores} != truth.keys():
            raise ValueError(f"{cond}: test IDs differ")
        errors[cond] = set()
        for row in scores:
            fake, real = json.loads(row["Score"])
            if (real - fake >= cuts["frozen"]) != truth[row["ID"]]:
                errors[cond].add(row["ID"])
    misses = {i for i in errors["snr10"] if not truth[i]}
    corrected = errors["clean"] - errors["band8"]
    if not (errors["snr10"] == errors["band8_snr10"]
            and len(misses) == len({speakers[i] for i in misses}) == 4
            and len(corrected) == 3 and len({speakers[i] for i in corrected}) == 2):
        raise ValueError("Paired error pattern differs")
    print("All 32 aggregate rows match. Four shared misses span four speakers.")
    print("Three corrected false alarms span two speakers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    verify(parser.parse_args().run_dir)
