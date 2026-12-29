"""Construct paired views of the same sources. Condition audio is never persisted."""
import csv
import hashlib
import io
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf

from .channel_simulator import CONDITIONS, transform

ITW_FOLDER = "release_in_the_wild/"
DEV_VIEWS = ("clean", "band8")


def stable_key(seed, text):
    return hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()


def itw_rows(archive, seed, limit):
    """Split on the full speaker roster before selecting a pilot by ZIP order."""
    metadata = {}
    with archive.open(ITW_FOLDER + "meta.csv") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            name = ITW_FOLDER + row["file"]
            if name in metadata or not row["speaker"].strip():
                raise ValueError(f"Bad or duplicate metadata for {name}")
            metadata[name] = row
    speakers = sorted({r["speaker"].strip() for r in metadata.values()},
                      key=lambda name: stable_key(seed, name))
    n = len(speakers)
    roles = {s: ("train" if i < n // 4 else "valid" if i < n // 2 else "test")
             for i, s in enumerate(speakers)}
    names = [p for p in archive.namelist() if p.endswith(".wav")]
    if len(names) != len(metadata) or set(names) != set(metadata):
        raise ValueError("In-the-Wild WAV members and metadata differ")
    if limit is not None and not 0 < limit <= len(names):
        raise ValueError("Pilot size out of range")
    for name in names[:limit]:
        r = metadata[name]
        speaker = r["speaker"].strip()
        label = {"bona-fide": "real", "spoof": "fake"}[r["label"].strip()]
        yield dict(ID="ItW-" + Path(name).stem, Label=label, Path=name, Attack="-",
                   Speaker=speaker, Proportion=roles[speaker], CRC=archive.getinfo(name).CRC)


def asv_rows(path, root):
    """Accept the combined CSV from protocols/ASVspoof2019-LA.py."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row["Path"].startswith("$ROOT/"):
                raise ValueError("Expected ASV paths beginning with $ROOT/")
            source = (root / row["Path"][6:].lstrip("/")).resolve()
            if not source.is_relative_to(root.resolve()) or not source.is_file():
                raise ValueError(f"Missing or invalid audio for {row['ID']}")
            if not row["ID"].startswith("ASV19LA-") or source.stem != row["ID"][8:]:
                raise ValueError("Expected ASV19LA- IDs matching filenames")
            expected = {"LA_T_": "train", "LA_D_": "valid", "LA_E_": "test"}
            if row["Proportion"] != expected.get(row["ID"][8:13]):
                raise ValueError(f"Unexpected split for {row['ID']}")
            row["Speaker"] = row["Speaker"].strip()
            row["Path"] = "$ROOT/" + source.relative_to(root.resolve()).as_posix()
            yield {k: row[k] for k in ("ID", "Label", "Path", "Attack", "Speaker", "Proportion")}


def validate(rows):
    for k in ("ID", "Path"):
        if len({r[k] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {k}")
    roles = {}
    for r in rows:
        if not r["Speaker"].strip() or not r["Attack"] or r["Proportion"] not in ("train", "valid", "test"):
            raise ValueError(f"Incomplete trial {r['ID']}")
        if roles.setdefault(r["Speaker"].strip(), r["Proportion"]) != r["Proportion"]:
            raise ValueError("A speaker occurs in multiple splits")
    for split in ("train", "valid", "test"):
        if {r["Label"] for r in rows if r["Proportion"] == split} != {"real", "fake"}:
            raise ValueError(f"Need both classes in {split}. Check protocol or increase pilot size.")


@contextmanager
def dataset(args):
    if args.itw:
        with zipfile.ZipFile(args.itw) as archive:
            rows = list(itw_rows(archive, args.seed, args.limit))
            validate(rows)
            yield rows, lambda row: io.BytesIO(archive.read(row["Path"]))
    else:
        if args.limit is not None or not args.audio_root:
            raise ValueError("Use --asv-csv with --audio-root and without --limit")
        rows = list(asv_rows(args.asv_csv, args.audio_root))
        validate(rows)
        yield rows, lambda row: args.audio_root / row["Path"][6:].lstrip("/")


def views(split):
    return CONDITIONS if split == "test" else DEV_VIEWS


def write_manifests(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        for cond in views(split):
            with (folder / f"{split}_{cond}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[*rows[0], "Condition"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(dict(r, Condition=cond) for r in rows if r["Proportion"] == split)


def make_views(source, row, seed, max_seconds=None):
    frames = -1 if max_seconds is None else int(max_seconds * 16000)
    x, rate = sf.read(source, frames=frames, dtype="float32")
    if rate != 16000 or x.ndim != 1 or len(x) < 400 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite 16 kHz mono speech >=25 ms for {row['ID']}")
    # Some FLOAT WAV peaks marginally exceed full scale. Apply the same
    # gain before every condition, without hard clipping the reference.
    x /= max(1.0, float(np.abs(x).max()))
    rng_seed = int(stable_key(seed, row["ID"])[:16], 16)
    return np.stack([transform(x, c, seed=rng_seed) for c in views(row["Proportion"])])
