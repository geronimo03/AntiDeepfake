"""Compare matched trials from AntiDeepfake's two-logit score CSVs.

Higher margin (real logit minus fake logit) means more evidence for real.
A score equal to the fixed threshold is accepted as real. All rates and
differences are fractions. No evaluation threshold is fitted on test data.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np


def _rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if not set(fields) <= set(header) or len(header) != len(set(header)):
            raise ValueError(f"{path}: invalid header, expected unique columns including {fields}")
        for row in reader:
            if None in row or any(not (row[k] or "").strip() for k in fields):
                raise ValueError(f"{path}:{reader.line_num}: malformed row")
            yield row


def _manifest(path, split):
    meta = {}
    for row in _rows(path, ("ID", "Label", "Speaker", "Attack")):
        key, label = row["ID"], row["Label"]
        if key in meta or label not in ("real", "fake") or row.get("Proportion", split) != split:
            raise ValueError(f"{path}: duplicate ID, invalid label or wrong split for {key}")
        meta[key] = (label == "real", row["Speaker"].strip(), row["Attack"].strip())
    if len({r[0] for r in meta.values()}) != 2:
        raise ValueError(f"{path}: both real and fake trials are required")
    return meta


def _margins(manifest_dir, score_dir, split, condition, clean):
    """Validate the full join before sorting scores into clean manifest order."""
    name = f"{split}_{condition}.csv"
    if condition != "clean" and _manifest(Path(manifest_dir) / name, split) != clean:
        raise ValueError(f"{name}: IDs, labels, speakers or attacks differ from clean")
    path = Path(score_dir) / name
    scores = {}
    for row in _rows(path, ("ID", "Score", "Label")):
        key = row["ID"]
        if key not in clean or key in scores:
            raise ValueError(f"{path}: unexpected or duplicate score for {key}")
        if row["Label"] != str(int(clean[key][0])):
            raise ValueError(f"{path}: wrong score label for {key}")
        z = json.loads(row["Score"])
        if not (isinstance(z, list) and len(z) == 2 and
                all(type(x) in (float, int) and math.isfinite(x) for x in z) and
                math.isfinite(z[1] - z[0])):
            raise ValueError(f"{path}: invalid [fake, real] logits for {key}")
        scores[key] = z[1] - z[0]
    if len(scores) != len(clean):
        raise ValueError(f"{path}: missing {len(clean) - len(scores)} scores")
    return np.fromiter((scores[k] for k in clean), dtype=float, count=len(clean))


def _curve(real, margin):
    """Return interpolated EER, trapezoidal ROC-AUC and a realizable cut."""
    # Sweep from accepting every trial to rejecting all. Never split ties.
    values, groups = np.unique(margin, return_inverse=True)
    n_real, n_fake = real.sum(), (~real).sum()
    false_alarms = np.r_[0, np.cumsum(np.bincount(groups[real], minlength=len(values)))]
    misses = n_fake - np.r_[0, np.cumsum(np.bincount(groups[~real], minlength=len(values)))]
    alarm, miss = false_alarms / n_real, misses / n_fake
    # Compare gaps as integer counts over a common denominator for exact ties.
    gap = false_alarms * n_fake - misses * n_real
    eer = np.interp(0, gap, alarm)
    auc = np.sum((miss[:-1] - miss[1:]) * (1 - (alarm[:-1] + alarm[1:]) / 2))

    # Choose the closest observed point, favoring fewer false alarms on ties.
    # A midpoint leaves a buffer when the neighboring scores are distinct.
    i = int(np.argmin(np.abs(gap)))
    cut = values[i]
    if i:
        mid = values[i - 1] / 2 + values[i] / 2
        if mid > values[i - 1]:
            cut = mid
    return float(eer), float(auc), float(cut)


def fit_threshold(manifest_dir, score_dir, condition="clean"):
    """Choose the nearest attainable EER point using only development trials."""
    clean = _manifest(Path(manifest_dir) / "valid_clean.csv", "valid")
    margins = _margins(manifest_dir, score_dir, "valid", condition, clean)
    return _curve(np.array([row[0] for row in clean.values()]), margins)[2]


def _interval(speakers, change, bootstrap, seed):
    """Resample speakers within one class, keeping all their trial pairs."""
    _, group, size = np.unique(speakers, return_inverse=True, return_counts=True)
    if not bootstrap or len(size) < 2:
        return None, None
    net = np.bincount(group, weights=change)
    rng = np.random.default_rng(seed)
    draws = np.empty(bootstrap)
    # Bound memory even on large speaker populations.
    batch = max(1, 250000 // len(size))
    for start in range(0, bootstrap, batch):
        chunk = draws[start:start + batch]
        idx = rng.integers(len(size), size=(len(chunk), len(size)))
        chunk[:] = net[idx].sum(axis=1) / size[idx].sum(axis=1)
    return np.quantile(draws, [0.025, 0.975])


def _speaker_stats(speakers, wrong):
    """Summarize one class without exporting speaker identities."""
    _, group, size = np.unique(speakers, return_inverse=True, return_counts=True)
    errors = np.bincount(group, weights=wrong)
    macro = np.mean(errors / size)
    if len(size) == 1:
        return 1, size[0], macro, None, None
    # Keep the original operating point when leaving each speaker out.
    loo = (errors.sum() - errors) / (size.sum() - size)
    return len(size), size.max(), macro, loo.min(), loo.max()


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split(","))
        writer.writerows(rows)


def _flips(before, after, speakers, bootstrap, seed):
    delta = after.astype(int) - before
    ci = _interval(speakers, delta, bootstrap, seed)
    return len(delta), (delta > 0).sum(), (delta < 0).sum(), delta.mean(), *ci


def compare_systems(manifests, scores, output, conditions, cuts, *, bootstrap, seed):
    """Compare operating points on the same clips, conditional on the fitted heads and cuts."""
    clean = _manifest(manifests / "test_clean.csv", "test")
    labels, speakers, _ = zip(*clean.values())
    real, speakers = np.array(labels), np.array(speakers)
    comparisons = [("frozen", "recalibrated"), ("frozen", "clean_head"),
                   ("clean_head", "augmented_head")]
    rows = []
    for cond in conditions:
        margins = {name: _margins(manifests, scores / name, "test", cond, clean)
                   for name in ("frozen", "clean_head", "augmented_head")}
        margins["recalibrated"] = margins["frozen"]
        wrong = {k: (z >= cuts[k]) != real for k, z in margins.items()}
        for ref, system in comparisons:
            for metric, mask in (("false_alarm", real), ("miss", ~real)):
                diffs = _flips(wrong[ref][mask], wrong[system][mask], speakers[mask],
                               bootstrap, seed)
                rows.append((cond, ref, system, metric, *diffs))
    _write(output / "systems.csv",
           "condition,reference,system,metric,n,worsened,improved,delta,ci_low,ci_high", rows)


def evaluate(manifest_dir, score_dir, output_dir, conditions, *, bootstrap=1000,
             seed=1234, threshold=None):
    """Validate paired CSVs, write aggregate results and return the cut.

    Fit a single clean-development cut unless a frozen cut is provided.
    Intervals are conditional on that cut. Worsened and improved are counts of
    new errors and corrected errors, relative to the indicated reference.
    """
    if "clean" not in conditions or len(set(conditions)) != len(conditions):
        raise ValueError("provide distinct conditions including clean")
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    if threshold is None:
        threshold = fit_threshold(manifest_dir, score_dir)
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")

    clean = _manifest(Path(manifest_dir) / "test_clean.csv", "test")
    valid = _manifest(Path(manifest_dir) / "valid_clean.csv", "valid")
    if clean.keys() & valid.keys():
        raise ValueError("test and valid IDs overlap")
    labels, speakers, attacks = zip(*clean.values())
    if not set(speakers).isdisjoint(row[1] for row in valid.values()):
        raise ValueError("test and valid speakers overlap")
    real, speakers, attacks = np.array(labels), np.array(speakers), np.array(attacks)
    classes = (("false_alarm", real), ("miss", ~real))
    metrics, per_attack, by_speaker, paired, errors = [], [], [], [], {}
    for cond in conditions:
        scores = _margins(manifest_dir, score_dir, "test", cond, clean)
        eer, auc, _ = _curve(real, scores)
        wrong = errors[cond] = (scores >= threshold) != real
        metrics.append((cond, real.sum(), (~real).sum(), eer, auc, wrong[real].mean(),
                        wrong[~real].mean(), threshold))
        for metric, mask in classes:
            by_speaker.append((cond, metric, *_speaker_stats(speakers[mask], wrong[mask])))
        for attack in np.unique(attacks[~real & (attacks != "-")]):
            subset = wrong[~real & (attacks == attack)]
            per_attack.append((cond, attack, len(subset), subset.mean()))

    for cond in conditions:
        if cond == "clean":
            continue
        references = ["clean"]
        if "band8" in errors and (cond in ("mulaw", "alaw") or cond.startswith("band8_")):
            references.append("band8")
        for ref in references:
            for metric, mask in classes:
                diffs = _flips(errors[ref][mask], errors[cond][mask], speakers[mask],
                               bootstrap, seed)
                paired.append((ref, cond, metric, *diffs))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "metrics.csv",
           "condition,n_real,n_fake,eer,roc_auc,false_alarm,miss,threshold", metrics)
    _write(out / "per_attack.csv", "condition,attack,n_fake,miss", per_attack)
    _write(out / "by_speaker.csv",
           "condition,metric,n_speakers,largest_speaker_n,macro_rate,loo_rate_min,loo_rate_max",
           by_speaker)
    _write(out / "paired.csv",
           "reference,condition,metric,n,worsened,improved,delta,ci_low,ci_high", paired)
    return float(threshold)
