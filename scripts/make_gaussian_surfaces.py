"""Draw the universal-map risk surface across four tasks in each mechanism."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-auditor", action="store_true")
    args = parser.parse_args()
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
    table = json.loads(Path("results/M1_gaussian_summary.json").read_text())
    data = {(r["mechanism"], r["K"], r["H"]): np.mean(r["universal_risk"])
            for r in table["cross_task"] if r["horizon_steps"] == 1 and r["trained_task"] == 0}
    systems = [
        ("observable_hidden", "Observable hidden variable"),
        ("independent_driver", "Independent stochastic driver"),
        ("shared_slow", "Shared slow mode"),
        ("coupled_oscillators", "Coupled oscillators"),
    ]
    beads = [2, 4, 6]
    histories = [1, 2, 4, 8, 16]
    norm = LogNorm(1e-3, 1.)
    fig, axs = plt.subplots(2, 2, layout="constrained", figsize=(7.2, 5.2), sharex=True, sharey=True)
    for ax, (name, title) in zip(axs.flat, systems, strict=True):
        grid = np.array([[data[name, k, h] for h in histories] for k in beads])
        mesh = ax.imshow(grid, norm=norm, cmap="viridis_r", aspect="auto", origin="lower")
        for y, row in enumerate(grid):
            for x, val in enumerate(row):
                ax.text(x, y, f"{val:.3f}", ha="center", va="center",
                        color="white" if norm(val) > .47 else "black")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(range(len(histories)), labels=[str(h) for h in histories])
        ax.set_yticks(range(len(beads)), labels=[str(k) for k in beads])
    fig.suptitle("Universal mapping across four tasks", fontweight="bold")
    fig.supxlabel("History length H (frames, including current)")
    fig.supylabel("Number of observed coordinates K")
    colorbar = fig.colorbar(mesh, ax=axs, pad=.035, shrink=.82)
    colorbar.set_label("Mean normalized one-step prediction risk")
    fig.canvas.draw()
    output = Path("figures/M1_gaussian_oracle_KH")
    if args.figure_auditor:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=output.with_suffix(".alignment.json"), strict=True)
    for extension in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(extension), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
