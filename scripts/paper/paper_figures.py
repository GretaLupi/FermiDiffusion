"""Main-text Figs. 3-6 from this repo's run records, d_cond = 64.

    python scripts/paper/paper_figures.py [--output figures/paper]
        -> fig3_square_lattice, fig4_nbse2, fig5_tase2, fig6_experiment (.pdf, .png)

Benchmark figures, one per material (results/square_lattice, results/nbse2, results/tase2_chiral):
(a) three test samples, target and prediction, with MaxMetric; (b) MaxMetric versus sampling
noise sigma (mean line); (c) the same draws' input QPI and the QPI re-simulated from the
prediction, with the round-trip r; (d) r versus sigma (median line, as the text quotes medians;
the sigma = 5 noise control runs below the axis), with the medians for the true Hamiltonian
re-simulated and for different test samples. NbSe2 maps show the masked pixels in grey. The examples are sigma = 0 round-trip draws
(dcond64/benchmark/roundtrip_examples_sigma_0.npz, from ``<roundtrip module> --test-examples``),
one per target cluster (panels.select_benchmark_representatives), from the band edge
towards mid-band.

Experimental figure: NbSe2 (a, b) and 1T-TaSe2 (c, d). (a, c) Each map split at q_x = 0, the
measured input on the left and the QPI re-simulated from the median-r draw on the right, each half
in its own colour window (both maps are C6-symmetric, so half a map shows all of it); below, that
draw. The last column is a bias where the round trip fails. (b, d) Round-trip r versus bias: median
and 10-90 % range of 10 draws, the biases shown in (a, c) marked, against the test-set r.

Reads stored results only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from panels import format_performance_axis, metric_panel, select_benchmark_representatives
from style import (APS_SC, APS_W, AXIS_LW, FS_LABEL, FS_LEGEND, FS_PANEL, FS_TICK, GUIDE_LW, NEUTRAL_COLOR,
                   QPI_PERCENTILES, SELECTED_COLOR, SERIES_COLORS, mask_patch, panel_label, save_figure, set_style,
                   show_image, show_split)

from fermidiffusion.benchmark import SIGMAS, draw_file
from fermidiffusion.nbse2.dataset import QPI_EXTENT as NBSE2_EXTENT
from fermidiffusion.nbse2.experiment import CDW_MASK, WINDOW, masks
from fermidiffusion.square_lattice import dispersion

REPO = Path(__file__).resolve().parents[2]
DIM = 64
FULL_RANGE = (0.0, 100.0)       # Fermi surfaces on their whole log scale, as in Figs. 1-2
BENCHMARKS = (("square_lattice", "Square lattice", "fig3_square_lattice"),
              ("nbse2", r"NbSe$_2$", "fig4_nbse2"),
              ("tase2_chiral", r"1T-TaSe$_2$", "fig5_tase2"))
# run, title, biases shown (mV), a bias where the round trip fails, working window (mV) or None
EXPERIMENTS = (("nbse2", r"NbSe$_2$", (20, 50, 80), 200, (20, 80)),
               ("tase2_chiral", r"1T-TaSe$_2$", (-432, -72, 288), 198, None))
FAILED_R = 0.2                  # hollow markers below this round-trip r
NBSE2_DISCS = [((m1 + m2 / 2) / 3, m2 * np.sqrt(3) / 6) for m1 in range(-3, 4) for m2 in range(-3, 4)]


def nbse2_mask(ax):
    """The NbSe2 model-input mask (nbse2.experiment.masks) drawn over a map."""
    mask_patch(ax, WINDOW, NBSE2_DISCS, CDW_MASK, NBSE2_EXTENT)


def short(value: float, digits: int) -> str:
    """0.931 -> '.931', -0.12 -> '-.12' (the compact captions of Fig. 3)."""
    return f"{value:.{digits}f}".replace("0.", ".", 1).replace("-", "\u2212")


def band_quantile(run: Path, items: np.ndarray) -> np.ndarray:
    with np.load(run / "dataset" / "test.npz", allow_pickle=False) as data:
        if "energy_quantile" in data.files:
            return data["energy_quantile"][items].astype(float)
        return np.array([np.mean(dispersion(h, 64) < e) for h, e in zip(data["hoppings"][items], data["energy"][items])])


def load_benchmark(run: Path) -> dict:
    folder = run / f"dcond{DIM}"
    test = json.loads((folder / "roundtrip.json").read_text())["test"]
    with np.load(folder / "benchmark" / "roundtrip_examples_sigma_0.npz", allow_pickle=False) as data:
        ex = {k: data[k] for k in data.files if data[k].ndim}
    stored = test["sigmas"][str(SIGMAS[0])]
    assert list(ex["items"]) == stored["items"] and np.allclose(ex["r"], stored["r_pred"], atol=1e-6), \
        f"{folder}: roundtrip_examples_sigma_0.npz does not reproduce roundtrip.json"
    rows = np.asarray(select_benchmark_representatives(ex["items"], ex["target"], ex["maxmetric"]), dtype=int)
    quantile = band_quantile(run, ex["items"][rows])
    rows = rows[np.argsort(np.minimum(quantile, 1.0 - quantile))]
    return {"maxmetric": [np.load(draw_file(folder / "benchmark", s))["maxmetric"].astype(float)
                          for s in range(len(SIGMAS))],
            "r": [np.asarray(test["sigmas"][str(s)]["r_pred"], dtype=float) for s in SIGMAS],
            "r_true": float(np.median(test["r_true"])), "r_other": float(np.median(test["r_other"])),
            "examples": {k: v[rows] for k, v in ex.items()}}


def image_block(fig, spec, rows, captions, title, mask=None):
    """Two rows of three images, ``rows`` = [(label, images, percentiles), ...], with the
    captions above the second row and the title above the first; the NbSe2 ``mask`` applies to
    QPI rows."""
    grid = spec.subgridspec(2, 3, wspace=0.08, hspace=0.22)
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(2)])
    for row, (label, images, percentiles) in zip(axes, rows):
        for ax, image in zip(row, images):
            masked = mask is not None and percentiles == QPI_PERCENTILES
            show_image(ax, image, percentiles, mask=mask if masked else None)
            if masked:
                nbse2_mask(ax)
            ax.set_axis_off()
        row[0].text(-0.15, 0.5, label, transform=row[0].transAxes, ha="center", va="center", rotation=90,
                    fontsize=FS_LEGEND, fontweight="bold", clip_on=False)
    for ax, caption in zip(axes[1], captions):
        ax.set_title(caption, fontsize=FS_LEGEND, pad=1.5, linespacing=0.85)
    axes[0, 0].text(-0.10, 1.15, title, transform=axes[0, 0].transAxes, ha="left", va="bottom",
                    fontsize=FS_PANEL, fontweight="bold", clip_on=False)
    return axes


def noise_panel(ax, values, label, rng, ylim=(0.0, 1.0), show_x_labels=True, center=np.mean):
    """Fig. 3 metric panel for one d_cond: every value, the mean (or ``center``) and the 5-95 % envelope."""
    sigma = np.asarray(SIGMAS)
    metric_panel(ax, sigma, values, SERIES_COLORS[0], rf"$d_{{\mathrm{{cond}}}} = {DIM}$", rng, center)
    format_performance_axis(ax, sigma)
    ax.set_ylim(*ylim)
    ax.set_yticks(np.round(np.arange(ylim[0], ylim[1] + 1e-9, 0.2), 1))
    ax.set_ylabel(label, labelpad=1)
    if not show_x_labels:
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlabel("")


def benchmark_figure(plt, run: Path, title: str, stem: Path) -> dict:
    data = load_benchmark(run)
    mask = masks()[1] if run.name == "nbse2" else None
    ex = data["examples"]
    fig = plt.figure(figsize=(APS_SC, APS_SC * 1.05))
    outer = fig.add_gridspec(2, 2, width_ratios=(1.28, 1.0), left=0.075, right=0.985, bottom=0.105, top=0.94,
                             wspace=0.44, hspace=0.32)
    rng = np.random.default_rng(7)
    image_block(fig, outer[0, 0], [("Target", ex["target"], FULL_RANGE), ("Prediction", ex["prediction"], FULL_RANGE)],
                [f"MM={short(v, 3)}" for v in ex["maxmetric"]], f"a) {title}")
    image_block(fig, outer[1, 0], [("Input", ex["qpi"], QPI_PERCENTILES),
                                   ("Re-simulated", ex["simulated_qpi"], QPI_PERCENTILES)],
                [f"$r$={short(v, 2)}" for v in ex["r"]], "c) Round trip", mask)

    mm_ax, r_ax = fig.add_subplot(outer[0, 1]), fig.add_subplot(outer[1, 1])
    noise_panel(mm_ax, data["maxmetric"], "MaxMetric", rng, show_x_labels=False)
    noise_panel(r_ax, data["r"], "Round-trip $r$", rng, ylim=(-0.4, 1.0), center=np.median)
    # labels between the sigma columns, where there are no points
    for value, label, style, x in ((data["r_true"], "true $H$", "-", 2.6), (data["r_other"], "other sample", ":", 0.5)):
        r_ax.axhline(value, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=style, zorder=3)
        r_ax.text(x, value - 0.02, label, ha="center", va="top", fontsize=FS_LEGEND, color=NEUTRAL_COLOR, zorder=8)
    panel_label(mm_ax, "b)")
    panel_label(r_ax, "d)")
    save_figure(fig, stem, bbox_inches=None)
    plt.close(fig)
    return {"examples": [int(i) for i in ex["items"]], "maxmetric": [float(v) for v in ex["maxmetric"]],
            "r": [float(v) for v in ex["r"]], "mean_mm": [float(np.mean(v)) for v in data["maxmetric"]],
            "median_r": [float(np.median(v)) for v in data["r"]], "r_true": data["r_true"],
            "r_other": data["r_other"]}


def load_experiment(run: Path) -> dict:
    folder = run / f"dcond{DIM}"
    roundtrip = json.loads((folder / "roundtrip.json").read_text())
    with np.load(folder / "experiment" / "c6sym" / "roundtrip_examples.npz", allow_pickle=False) as data:
        ex = {k: data[k] for k in ("bias_mV", "r", "measured_qpi", "simulated_qpi", "sample")}
    rows = roundtrip["experiment"]["c6sym"]
    return {"examples": ex, "bias": np.array([r["bias_mV"] for r in rows]),
            "r": [np.asarray(r["r"], dtype=float) for r in rows],
            "test_r": np.asarray(roundtrip["test"]["sigmas"][str(SIGMAS[0])]["r_pred"], dtype=float)}


def split_strip(fig, spec, data, shown, failed, mask, title):
    """Split measured | re-simulated QPI above the draw, for the biases ``shown`` and ``failed``
    (set apart by a gap); the best of ``shown`` framed in gold."""
    ex = data["examples"]
    biases = (*shown, failed)
    grid = spec.subgridspec(2, 5, width_ratios=(1, 1, 1, 0.12, 1), wspace=0.06, hspace=0.06)
    picks = [int(np.argmin(np.abs(ex["bias_mV"] - b))) for b in biases]
    best = int(np.argmax([ex["r"][m] for m in picks[:-1]]))
    for column, (bias, m) in enumerate(zip(biases, picks)):
        slot = column if column < 3 else 4
        qpi_ax, fermi_ax = fig.add_subplot(grid[0, slot]), fig.add_subplot(grid[1, slot])
        show_split(qpi_ax, ex["measured_qpi"][m], ex["simulated_qpi"][m], mask=mask, seam=(0.17, 1.0))
        if mask is not None:
            nbse2_mask(qpi_ax)
        show_image(fermi_ax, ex["sample"][m], FULL_RANGE)
        color = NEUTRAL_COLOR if bias == failed else "black"
        qpi_ax.set_title(f"{bias:.0f} mV".replace("-", "\u2212"), fontsize=FS_LEGEND, pad=1.5, color=color)
        qpi_ax.text(0.5, 0.03, f"$r$={short(ex['r'][m], 2)}", transform=qpi_ax.transAxes, ha="center", va="bottom",
                    fontsize=FS_LEGEND, color="white", zorder=5)
        for ax in (qpi_ax, fermi_ax):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(AXIS_LW * 1.6 if column == best else AXIS_LW * 0.5)
                spine.set_color(SELECTED_COLOR if column == best else NEUTRAL_COLOR if bias == failed else "black")
        if column == 0:
            for x, ha, word in ((0.04, "left", "expt."), (0.96, "right", "re-sim.")):
                qpi_ax.text(x, 0.96, word, transform=qpi_ax.transAxes, ha=ha, va="top", fontsize=FS_TICK - 2,
                            color="white", zorder=5)
            for ax, label in ((qpi_ax, "QPI"), (fermi_ax, "Prediction")):
                ax.set_ylabel(label, fontsize=FS_LEGEND, fontweight="bold", labelpad=2)
            qpi_ax.text(-0.17, 1.22, title, transform=qpi_ax.transAxes, ha="left", va="bottom", fontsize=FS_PANEL,
                        fontweight="bold", clip_on=False)
    return biases


def bias_panel(ax, data, color, shown, failed, window, letter):
    bias, r = data["bias"], data["r"]
    median = np.array([np.median(v) for v in r])
    lo, hi = np.array([np.percentile(v, 10) for v in r]), np.array([np.percentile(v, 90) for v in r])
    test = data["test_r"]
    ax.axhspan(*np.percentile(test, (25, 75)), color=NEUTRAL_COLOR, alpha=0.18, lw=0, zorder=0)
    ax.axhline(np.median(test), color=NEUTRAL_COLOR, lw=GUIDE_LW, zorder=1)
    ax.axhline(0.0, color="0.85", lw=GUIDE_LW * 0.7, zorder=0)
    step = np.median(np.diff(bias))
    if window:
        ax.axvspan(window[0] - step / 2, window[1] + step / 2, color=SELECTED_COLOR, alpha=0.28, lw=0, zorder=0)
    ax.errorbar(bias, median, yerr=[median - lo, hi - median], fmt="none", ecolor=color, elinewidth=0.7, zorder=2)
    ax.plot(bias, median, color=color, lw=0.6, alpha=0.6, zorder=2)
    good = median >= FAILED_R
    ax.scatter(bias[good], median[good], s=9, color=color, zorder=3, linewidths=0)
    ax.scatter(bias[~good], median[~good], s=9, facecolor="white", edgecolor=color, linewidths=0.7, zorder=3)
    ax.set_ylim(-0.45, 1.0)
    ax.set_xlim(bias.min() - step, bias.max() + step)
    for biases, marker_color in ((shown, SELECTED_COLOR), ((failed,), NEUTRAL_COLOR)):
        ax.plot(biases, np.full(len(biases), -0.405), ls="none", marker="^", ms=4, color=marker_color,
                markeredgecolor="0.25", markeredgewidth=0.4, zorder=6)
    q25 = np.percentile(test, 25)
    inside = np.median(test) - q25 > 0.12        # room inside the band, below its median line
    ax.text(bias.min() - step * 0.6, (q25 + np.median(test)) / 2 if inside else q25 - 0.02, "test set (IQR)",
            ha="left", va="center" if inside else "top", fontsize=FS_LEGEND, color=NEUTRAL_COLOR, zorder=6)
    ax.set_ylabel("Round-trip $r$")
    ax.set_yticks(np.round(np.arange(-0.4, 1.01, 0.2), 1))
    ax.grid(True, axis="y", color="0.92", lw=GUIDE_LW * 0.6)
    ax.set_axisbelow(True)
    panel_label(ax, letter)


def experiment_figure(plt, stem: Path) -> dict:
    fig = plt.figure(figsize=(APS_W, APS_W * 0.62))
    outer = fig.add_gridspec(2, 2, width_ratios=(1.12, 1.0), left=0.045, right=0.985, bottom=0.085, top=0.93,
                             wspace=0.21, hspace=0.42)
    summary = {}
    band = masks()[1]
    for row, ((key, title, shown, failed, window), color) in enumerate(zip(EXPERIMENTS, SERIES_COLORS)):
        data = load_experiment(REPO / "results" / key)
        letters = ("a)", "b)") if row == 0 else ("c)", "d)")
        split_strip(fig, outer[row, 0], data, shown, failed, band if key == "nbse2" else None,
                    f"{letters[0]} {title}")
        ax = fig.add_subplot(outer[row, 1])
        bias_panel(ax, data, color, shown, failed, window, letters[1])
        ax.set_xlabel("Bias (mV)")
        summary[key] = {f"{b} mV": float(np.median(data["r"][int(np.argmin(np.abs(data["bias"] - b)))]))
                        for b in (*shown, failed)}
    save_figure(fig, stem, bbox_inches=None)
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "figures" / "paper")
    args = parser.parse_args()
    plt = set_style()
    summary = {key: benchmark_figure(plt, REPO / "results" / key, title, args.output / stem)
               for key, title, stem in BENCHMARKS}
    summary["experiment"] = experiment_figure(plt, args.output / "fig6_experiment")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
