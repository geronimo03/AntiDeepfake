"""Run the paired telephony study with fixed development thresholds."""
import argparse
import csv
import hashlib
import json
import math
import platform
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .adaptation import fit_head
from .channel_simulator import CONDITIONS
from .evaluate_robustness import compare_systems, evaluate, fit_threshold
from .extract import CHECKPOINT_SHA256, extract, load_model
from .generate_protocols import DEV_VIEWS, dataset, views, write_manifests


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--itw", type=Path, help="In-the-Wild release ZIP")
    source.add_argument("--asv-csv", type=Path, help="NII ASVspoof2019-LA CSV (in-domain check)")
    p.add_argument("--audio-root", type=Path, help="replacement for $ROOT in ASV paths")
    p.add_argument("--checkpoint", required=True, type=Path, help="NII MMS-300M model.safetensors")
    p.add_argument("--out", type=Path, required=True, help="separate directory for each run")
    p.add_argument("--limit", type=int, help="first N In-the-Wild WAVs in archive order")
    p.add_argument("--max-seconds", type=float, help="use up to this many seconds from the start")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8, help="max simultaneous views per clip")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args(argv)
    if args.itw and args.audio_root:
        p.error("--audio-root only applies to --asv-csv")
    if args.asv_csv and (not args.audio_root or args.limit is not None):
        p.error("--asv-csv requires --audio-root and no --limit")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds < .025):
        p.error("expected at least 0.025 seconds")
    if args.threads < 1 or args.batch_size < 1 or args.bootstrap < 0 or not 0 <= args.seed < 2**32:
        p.error("check thread, batch, seed and bootstrap arguments")
    return args


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def describe(args, rows, splits):
    spec = {k: v for k, v in vars(args).items() if k not in
            ("itw", "asv_csv", "audio_root", "checkpoint", "out")}
    spec.update(
        dataset="In-the-Wild" if args.itw else "ASVspoof2019-LA (upstream training overlap)",
        checkpoint_sha256=CHECKPOINT_SHA256,
        protocol_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        conditions=list(CONDITIONS),
        python=platform.python_version(),
        versions={k: version(k) for k in ("torch", "numpy", "scipy", "safetensors", "soundfile")},
        splits={key: dict(real=sum(r["Label"] == "real" for r in group),
                          fake=sum(r["Label"] == "fake" for r in group),
                          speakers=len({r["Speaker"] for r in group}))
                for key, group in splits.items()})
    return spec


def score(rows, outputs, heads, folder):
    """Stream logits to disk. Preserve the original frozen logits verbatim."""
    split = rows[0]["Proportion"]
    with ExitStack() as stack:
        writers = {}
        for name in ("frozen", *heads):
            (folder / name).mkdir(parents=True, exist_ok=True)
            for view in views(split):
                path = folder / name / f"{split}_{view}.csv"
                f = stack.enter_context(path.open("w", newline="", encoding="utf-8"))
                writer = writers[name, view] = csv.writer(f, lineterminator="\n")
                writer.writerow(["ID", "Score", "Label"])
        for row, (logits, x) in zip(rows, outputs, strict=True):
            predictions = {"frozen": logits}
            for name, theta in heads.items():
                margin = x @ theta[:-1] + theta[-1]
                predictions[name] = np.stack([-margin / 2, margin / 2], axis=1)
            for name, pred in predictions.items():
                for view, pair in zip(views(split), pred, strict=True):
                    writers[name, view].writerow(
                        [row["ID"], json.dumps(pair.tolist()), int(row["Label"] == "real")])


def run(args):
    import torch

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.asv_csv:
        print("ASVspoof2019-LA eval overlaps NII training. Interpret as sensitivity only.")
    root, manifests, scores = args.out, args.out / "manifests", args.out / "scores"
    with dataset(args) as (rows, get_source):
        splits = {s: [r for r in rows if r["Proportion"] == s] for s in ("train", "valid", "test")}
        spec = describe(args, rows, splits)
        config = root / "run.json"
        if config.is_file() and json.loads(config.read_text(encoding="utf-8")) != spec:
            raise ValueError("Run configuration changed. Choose a fresh --out directory.")
        root.mkdir(parents=True, exist_ok=True)
        save_json(config, spec)
        write_manifests(rows, manifests)
        model, initial = load_model(args.checkpoint, args.device)

        def outputs(split):
            yield from extract(model, splits[split], get_source, root / "cache", args)

        train = np.stack([x for _, x in outputs("train")])
        features = {c: train[:, i] for i, c in enumerate(DEV_VIEWS)}
        labels = np.array([r["Label"] == "real" for r in splits["train"]], dtype=int)
        heads = {name: fit_head(features, labels, initial, augment=augment)
                 for name, augment in (("clean_head", False), ("augmented_head", True))}
        np.savez(root / "heads.npz", **heads)
        del train, features

        score(splits["valid"], outputs("valid"), heads, scores)
        thresholds = {k: fit_threshold(manifests, scores / k) for k in ("frozen", *heads)}
        thresholds["recalibrated"] = fit_threshold(manifests, scores / "frozen", "band8")
        save_json(root / "thresholds.json", thresholds)
        score(splits["test"], outputs("test"), heads, scores)

    for name, cut in thresholds.items():
        system = "frozen" if name == "recalibrated" else name
        evaluate(manifests, scores / system, root / "results" / name, CONDITIONS,
                 threshold=cut, bootstrap=args.bootstrap, seed=args.seed)
    compare_systems(manifests, scores, root / "results", CONDITIONS, thresholds,
                    bootstrap=args.bootstrap, seed=args.seed)
    print(f"Aggregate metrics saved to {root / 'results'}")


if __name__ == "__main__":
    run(parse_args())
