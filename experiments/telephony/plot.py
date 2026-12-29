"""Render paired changes from an aggregate results directory, without audio or Torch."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

LABELS = {
    "band8": "8 kHz round trip",
    "mulaw": "8 kHz + G.711 μ-law",
    "alaw": "8 kHz + G.711 A-law",
    "band8_snr20": "8 kHz + 20 dB noise",
    "band8_snr10": "8 kHz + 10 dB noise",
    "snr20": "16 kHz + 20 dB noise",
    "snr10": "16 kHz + 10 dB noise",
}


def plot(folder):
    with (folder / "paired.csv").open(encoding="utf-8", newline="") as f:
        rows = {(r["condition"], r["metric"]): r for r in csv.DictReader(f)
                if r["reference"] == "clean"}
    limits = [100 * float(v) for row in rows.values()
              for v in (row["delta"], row["ci_low"], row["ci_high"]) if v]
    lo = min(-10, 10 * math.floor(min(limits) / 10))
    hi = max(10, 10 * math.ceil(max(limits) / 10))
    step = 10 * math.ceil((hi - lo) / 60)
    color = "#142d44"
    fig = Figure(figsize=(11.6, 5.2), facecolor="white")
    fig.subplots_adjust(left=.216, right=.973, top=.77, bottom=.178, wspace=.13)
    fig.text(.035, .902, "Change in error rate from the original audio",
             fontsize=19, weight="bold", color=color)
    for i, (axis, (metric, name, ink)) in enumerate(zip(fig.subplots(1, 2), [
            ("false_alarm", "Genuine clips flagged as fake", "#076e79"),
            ("miss", "Fake clips accepted as real", "#a04226")])):
        n = rows["band8", metric]["n"]
        axis.set_title(f"{name}  (n = {n})", pad=11, size=12, weight="bold", color=ink)
        axis.set_xlim(lo - 3, hi + 3)
        axis.set_ylim(len(LABELS) - .5, -.5)
        axis.set_yticks(range(len(LABELS)), list(LABELS.values()) if not i else [])
        axis.set_xticks([*range(-step, lo - 1, -step), *range(0, hi + 1, step)])
        axis.tick_params(length=0, pad=8, colors=color, labelsize=10)
        axis.spines[:].set_visible(False)
        axis.grid(axis="x", color="#d6e1e8", zorder=0, lw=.7)
        axis.axvline(0, color="#5a6e7f", lw=1.2)
        for j, cond in enumerate(LABELS):
            row = rows[cond, metric]
            if j % 2 == 0:
                axis.axhspan(j - .5, j + .5, color="#f1f6f9", zorder=0)
            if row["ci_low"]:
                lower, upper = 100 * float(row["ci_low"]), 100 * float(row["ci_high"])
                axis.plot([lower, upper], [j, j], color=ink, lw=2.3, marker="|", markersize=9)
            axis.plot(100 * float(row["delta"]), j, "o", ms=9, color=ink, mec="white")
    caption = "Percentage points. Positive values mean more errors."
    if any(r["ci_low"] for r in rows.values()):
        caption += " Bars show 95% paired speaker-bootstrap intervals."
    fig.text(.035, .039, caption, color="#425665", fontsize=10.5)
    with mpl.rc_context({"svg.hashsalt": "paired-telephony"}):
        fig.savefig(folder / "changes.svg", metadata={"Date": None})
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="directory containing paired.csv")
    plot(p.parse_args().folder)
