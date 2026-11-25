"""Render matched-map history effects from the saved Gaussian risk grid."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def figure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-auditor", action="store_true",
                        help="use the optional local rendered-layout auditor")
    args = parser.parse_args()
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.right": False, "axes.spines.top": False})
    selected = {}
    with Path("results/M1_gaussian_candidates.csv").open() as handle:
        for row in csv.DictReader(handle):
            if (row["subset"], row["task"], row["horizon_steps"]) == ("0 2", "0", "1"):
                selected.setdefault(row["mechanism"], {})[int(row["H"])] = float(row["normalized_risk"])
    labels = {
        "observable_hidden": "Observable hidden variable",
        "independent_driver": "Independent stochastic driver",
        "shared_slow": "Shared slow mode",
        "coupled_oscillators": "Coupled oscillators",
    }
    colors = ["#155c83", "#8c6352", "#515661", "#178678"]
    markers = ["o", "D", "s", "^"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    for (key, label), color, marker in zip(labels.items(), colors, markers, strict=True):
        histories = sorted(selected[key])
        ax.plot(histories, [selected[key][h] for h in histories], label=label, color=color, marker=marker,
                linewidth=1.5, markersize=3.4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(histories, labels=[str(h) for h in histories])
    ax.set_yscale("log")
    ax.set_yticks([.003, .01, .03, .1, .3, 1.], labels=["0.003", "0.01", "0.03", "0.1", "0.3", "1"])
    ax.set_xlabel("History length H (frames, including current)")
    ax.set_ylabel("Normalized one-step prediction risk")
    ax.set_title("History under a fixed two-coordinate map", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#e6e9ed", linewidth=.6)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    fig.canvas.draw()
    name = Path("figures/M1_fixed_mapping_history")
    if args.figure_auditor:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=name.with_suffix(".alignment.json"), strict=True)
    for extension in (".pdf", ".svg", ".png"):
        fig.savefig(name.with_suffix(extension), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    figure()
