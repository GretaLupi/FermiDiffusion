#!/usr/bin/env python3
"""Appendix figure of the TaSe2 energy-resolution test (fermidiffusion.tase2.broadening).

    python scripts/paper/broadening_figure.py [--out-dir results/tase2_chiral/broadening]
        -> figures/appendix/figA_tase2_broadening.{pdf,png}

(a) Two test samples, one in the lower and one in the upper half of the band: the input QPI at increasing LDOS
broadening eta and, below it, the Fermi surface the model draws from it (the first draw of the benchmark, the
same initial noise at every eta), with the target on the left. (b) D (MaxMetric in the code) against eta. (c) Energy
of the cut, |E - E_true| / W, read by the model (matched library entry) and by the oracle (true band,
best-correlated quantile), with a random cut as reference. (d) QPI fidelity F (round-trip r in the code) against
eta, with the true Hamiltonian re-simulated and the other test maps as references. Before the GPU draws exist only
the QPI rows are drawn. fig7_tase2.py reuses load() and curve_panels() for the lower half of Fig. 7.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "paper"), str(REPO / "src")]
from style import (APS_W, AXIS_LW, FERMI_CMAP, FERMI_PERCENTILES, FS_LABEL, FS_LEGEND, FS_PANEL, GUIDE_LW,  # noqa: E402
                   NEUTRAL_COLOR, SERIES_COLORS, panel_label, save_figure, set_style, show_image)

from fermidiffusion.tase2.broadening import ETAS, draws_dir, test_file  # noqa: E402

SHOWN = (1.0, 2.0, 4.0, 8.0, 20.0)       # meV
FLOOR = 0.237                            # MaxMetric between two different TaSe2 test targets (App. B)


def frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LW)


def first_draws(out_dir, eta):
    """Prediction and MaxMetric of the first draw of every test map, or None before the draws exist."""
    path = draws_dir(out_dir, eta) / "maxmetric_sigma_0.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        items, predictions, mm = data["dataset_indices"], data["predictions"], data["maxmetric"]
    first = {}
    for k, i in enumerate(items):
        first.setdefault(int(i), k)
    return {i: (predictions[k], float(mm[k])) for i, k in first.items()}


def pick_samples(test, reference) -> list[int]:
    """One map in the lower and one in the upper half of the band, each with the median eta = 1 MaxMetric
    of its half."""
    picks = []
    for low, high in ((0.1, 0.4), (0.6, 0.9)):
        rows = [i for i in reference if low <= test["energy_quantile"][i] < high]
        values = np.array([reference[i][1] for i in rows])
        picks.append(rows[int(np.argsort(values)[len(values) // 2])])
    return picks


def load(out_dir):
    """The QPI maps at the eta shown, the test set (eta = 1 meV), the first draws (None at an eta whose draws do not
    exist yet), the two samples shown and the summary of the analysis (None before all draws exist)."""
    out_dir = Path(out_dir)
    maps = {}
    for eta in SHOWN:
        with np.load(test_file(out_dir, eta)) as data:
            maps[eta] = data["qpi"]
            if eta == SHOWN[0]:
                test = {k: data[k] for k in ("fermi", "energy_meV", "energy_quantile", "band_min_meV",
                                             "band_max_meV")}
    draws = {eta: first_draws(out_dir, eta) for eta in SHOWN}
    with_draws = all(d is not None for d in draws.values())
    summary_path = out_dir / "broadening.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() and with_draws else None
    return maps, test, draws, pick_samples(test, draws[1.0]), summary


def curve_panels(fig, cells, summary, letters=("b)", "c)", "d)")):
    """The three panels against eta, in the three cells of the gridspec ``cells``: the mean D, the error of the
    selected cut and the QPI fidelity, labelled ``letters``. Also used by fig7_tase2.py."""
    rows = summary["rows"]
    eta = np.array([r["eta_meV"] for r in rows])
    width = summary["median_bandwidth_meV"]
    axes = [fig.add_subplot(cells[0, k]) for k in range(3)]
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_xlabel(r"Broadening $\eta$ (meV)")
        ax.axvline(width, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls="--")
        ax.text(width * 0.93, 0.97, "$W$", transform=ax.get_xaxis_transform(), ha="right", va="top",
                color=NEUTRAL_COLOR, fontsize=FS_LEGEND)
    ax = axes[0]
    ax.fill_between(eta, [r["mm_p05"] for r in rows], [r["mm_p95"] for r in rows], color=SERIES_COLORS[0],
                    alpha=0.15, lw=0)
    ax.plot(eta, [r["mm_mean"] for r in rows], "o-", ms=3, color=SERIES_COLORS[0])
    ax.axhline(FLOOR, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=":")
    ax.text(1.05, FLOOR - 0.03, "random pair", color=NEUTRAL_COLOR, fontsize=FS_LEGEND, va="top")
    ax.set_ylim(0, 1)
    ax.set_ylabel(r"$\mathcal{D}$")
    panel_label(ax, letters[0])
    ax = axes[1]
    ax.plot(eta, [r["cut_median_abs_error_over_W"] for r in rows], "o-", ms=3, color=SERIES_COLORS[0],
            label="model")
    ax.plot(eta, [r["oracle_median_abs_error_over_W"] for r in rows], "s-", ms=3, color=SERIES_COLORS[1],
            label="true band")
    ax.axhline(summary["chance_median_abs_error_over_W"], color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=":")
    ax.text(1.05, summary["chance_median_abs_error_over_W"] + 0.012, "random cut", color=NEUTRAL_COLOR,
            fontsize=FS_LEGEND)
    ax.set_ylim(0, 0.35)
    ax.set_ylabel(r"$|\Delta E|/W$ (median)")
    ax.legend(frameon=False, loc="center left")
    panel_label(ax, letters[1])
    ax = axes[2]
    r_pred = [np.percentile(r["r_pred"], (25, 50, 75)) for r in rows]
    ax.fill_between(eta, [p[0] for p in r_pred], [p[2] for p in r_pred], color=SERIES_COLORS[0], alpha=0.15, lw=0)
    ax.plot(eta, [p[1] for p in r_pred], "o-", ms=3, color=SERIES_COLORS[0])
    ax.plot(eta, [r["r_true_median"] for r in rows], "-", color=NEUTRAL_COLOR, lw=GUIDE_LW)
    ax.plot(eta, [r["r_other_median"] for r in rows], ":", color=NEUTRAL_COLOR, lw=GUIDE_LW + 0.25)
    ax.text(1.05, 0.5, "prediction", color=SERIES_COLORS[0], fontsize=FS_LEGEND)
    ax.text(5.2, 0.74, "true $H$", color=NEUTRAL_COLOR, fontsize=FS_LEGEND)
    ax.text(1.05, -0.04, "other sample", color=NEUTRAL_COLOR, fontsize=FS_LEGEND, va="top")
    ax.set_ylim(-0.2, 1)
    ax.set_ylabel(r"QPI fidelity $\mathcal{F}$")
    panel_label(ax, letters[2])
    return axes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=REPO / "results" / "tase2_chiral" / "broadening")
    parser.add_argument("--output", type=Path, default=REPO / "figures" / "appendix" / "figA_tase2_broadening")
    args = parser.parse_args()
    plt = set_style()

    maps, test, draws, samples, summary = load(args.out_dir)
    with_draws = all(d is not None for d in draws.values())

    rows_per_sample = 2 if with_draws else 1
    n_rows = rows_per_sample * len(samples)
    image_height = 0.98
    top_height = n_rows * image_height + 0.35
    bottom_height = 1.85 if summary else 0.0
    fig = plt.figure(figsize=(APS_W, top_height + bottom_height))
    frac = top_height / (top_height + bottom_height)
    # column 0: sample label (QPI rows) and target (prediction rows); column 1: gap for the row labels
    grid = fig.add_gridspec(n_rows, len(SHOWN) + 2, width_ratios=(1, 0.16) + (1,) * len(SHOWN), left=0.03,
                            right=0.99, top=1 - 0.3 / (top_height + bottom_height),
                            bottom=1 - frac + 0.02 * (1 - frac > 0), wspace=0.06, hspace=0.08)
    for s, index in enumerate(samples):
        energy = float(test["energy_meV"][index])
        width = float(test["band_max_meV"][index] - test["band_min_meV"][index])
        qpi_row, pred_row = rows_per_sample * s, rows_per_sample * s + 1
        label = fig.add_subplot(grid[qpi_row, 0])
        label.axis("off")
        label.text(0.5, 0.5, f"$E={energy:.1f}$ meV\n$W={width:.1f}$ meV",
                   ha="center", va="center", fontsize=FS_LEGEND, transform=label.transAxes)
        for c, eta in enumerate(SHOWN, start=2):
            ax = fig.add_subplot(grid[qpi_row, c])
            show_image(ax, maps[eta][index])
            frame(ax)
            if s == 0:
                ax.set_title(rf"$\eta={eta:g}$ meV", fontsize=FS_LABEL, pad=3)
            if c == 2:
                ax.set_ylabel("QPI", fontsize=FS_LEGEND)
            if with_draws:
                ax = fig.add_subplot(grid[pred_row, c])
                prediction, mm = draws[eta][index]
                show_image(ax, prediction, FERMI_PERCENTILES, cmap=FERMI_CMAP)
                frame(ax)
                ax.text(0.03, 0.04, rf"$\mathcal{{D}}$={mm:.2f}", color="white", fontsize=FS_LEGEND - 1, transform=ax.transAxes)
                if c == 2:
                    ax.set_ylabel("Prediction", fontsize=FS_LEGEND)
        if with_draws:
            ax = fig.add_subplot(grid[pred_row, 0])
            show_image(ax, np.log(test["fermi"][index]), FERMI_PERCENTILES, cmap=FERMI_CMAP)
            frame(ax)
            ax.set_ylabel("Target", fontsize=FS_LEGEND)
    fig.text(0.01, 1 - 0.12 / (top_height + bottom_height), "a)", fontweight="bold", fontsize=FS_PANEL, va="top")

    if summary:
        lower = fig.add_gridspec(1, 3, left=0.07, right=0.98, bottom=0.075 * (top_height + bottom_height) / bottom_height
                                 * (1 - frac), top=(1 - frac) - 0.06, wspace=0.42)
        curve_panels(fig, lower, summary)
    save_figure(fig, args.output, bbox_inches=None)
    print(args.output)


if __name__ == "__main__":
    main()
