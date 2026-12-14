"""Render the measured CSV. Matplotlib is optional and never feeds the engine."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def main(table, output):
    with table.open() as f:
        rows = list(csv.DictReader(f))

    def series(name, key):
        return np.array([float(x[key]) for x in rows if x["profile"] == name])

    x = 100 * series("FP64", "alpha")
    measured = series("FP64", "effect")
    predicted = series("FP64", "prediction")
    strict = series("strict", "effect")
    reverse = series("reverse", "effect")
    if len(x) != 101 or not np.allclose(x, np.arange(101)):
        raise ValueError("expected hundredths of a full dose")
    ink = "#122C3D"
    muted = "#425E6B"
    actual = "#006D66"
    local = "#B14124"
    paper = "#FCFBF8"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "axes.edgecolor": "#B9C8C9",
            "ytick.color": muted,
            "xtick.color": muted,
            "axes.facecolor": paper,
            "figure.facecolor": paper,
            "svg.hashsalt": "noetome-001a",
        }
    )
    fig = plt.figure(figsize=(13, 6.8))
    fig.text(
        0.062,
        0.928,
        "NOETOME   /   001A      •      FIXED-TOKEN INTERVENTION",
        color=actual,
        weight="bold",
        fontsize=10,
    )
    fig.text(0.062, 0.844, "The local slope predicts the wrong sign", fontsize=25, weight="bold")
    fig.text(
        0.062,
        0.787,
        "Pilot 3   ·   position 20   ·   layer 0, head 3   ·   pre-O mix scaled by 1 − α",
        fontsize=13,
        color=muted,
    )
    left = fig.add_axes([0.097, 0.225, 0.485, 0.47])
    right = fig.add_axes([0.696, 0.225, 0.263, 0.47])
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(True, axis="y", color="#D9E0E1", linewidth=0.75)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.axhline(0, color=ink, lw=1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.set_xlabel("Fraction removed", labelpad=10)
    left.set_title("Change in the logit margin", loc="left", fontsize=13, weight="bold", pad=15)
    left.set_xlim(-1, 103)
    left.set_ylim(-0.125, 0.101)
    left.set_xticks([0, 20, 40, 60, 80, 100])
    left.set_yticks([-0.1, -0.05, 0, 0.05, 0.1])
    left.plot(x, predicted, "--", color=local, lw=2.2)
    left.plot(x, measured, color=actual, lw=2.8)
    left.scatter(
        x[::10], strict[::10], s=24, facecolor=paper, edgecolor=actual, linewidth=1.5, zorder=3
    )
    left.annotate(
        f"Measured  {measured[-1]:+.5f}",
        (98, measured[-1]),
        xytext=(53, 0.078),
        color=actual,
        weight="bold",
        ha="center",
    )
    left.annotate(
        f"Local prediction  {predicted[-1]:+.5f}".replace("-", "−"),
        (100, predicted[-1]),
        xytext=(38, -0.11),
        color=local,
        weight="bold",
        ha="center",
    )
    left.annotate(
        "Zero crossing",
        (52.8, 0),
        xytext=(34, 0.034),
        ha="center",
        fontsize=11,
        color=muted,
        arrowprops={"arrowstyle": "->", "color": muted, "connectionstyle": "arc3,rad=-0.1"},
    )
    right.set_title("Near the crossing", loc="left", fontsize=13, weight="bold", pad=15)
    right.set_xlim(51.35, 53.65)
    right.set_xticks([52, 53])
    right.set_ylim(-0.00128, 0.00068)
    right.set_yticks([-0.001, -0.0005, 0, 0.0005])
    right.plot(x, measured, color=actual, lw=2.6)
    for i in (52, 53):
        right.scatter(x[i], strict[i], s=90, facecolor=paper, edgecolor=actual, linewidth=2, zorder=4)
        right.scatter(x[i], reverse[i], s=15, facecolor=ink, zorder=5)
        right.text(
            x[i] + (0.32 if i == 52 else -0.32),
            measured[i] + (-0.00024 if i == 52 else 0.00020),
            f"{measured[i]:+.6f}".replace("-", "−"),
            ha="center",
            color=actual,
            weight="bold",
        )
    fig.text(
        0.062,
        0.085,
        "Margin = logit 346 − logit 385. The dashed line extrapolates an FP64 centred difference at ±0.0001.",
        fontsize=10.5,
        color=muted,
    )
    fig.text(
        0.062,
        0.047,
        "The FP64 curve, strict FP32 circles and reversed-order FP32 dots agree on the signs at 52% and 53%.",
        fontsize=10.5,
        color=muted,
    )
    fig.savefig(output, metadata={"Date": None, "Creator": "Noetome"})
    if output.suffix == ".svg":
        output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
