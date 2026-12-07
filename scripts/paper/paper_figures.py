"""Main-text Figs. 3-6 and the measured 1T-TaSe2 figure of the appendix, from this repo's run
records, d_cond = 64.

    python scripts/paper/paper_figures.py [--output figures/paper]
        -> fig3_square_lattice, fig5_tase2, figA_tase2_experiment (.pdf, .png)

The NbSe2 figures (Figs. 4 and 6, run nbse2_tip) are made by scripts/nbse2_tip/paper_figures.py with the
functions of this module.

Benchmark figures, one per material (results/square_mirrored, results/nbse2_tip, results/tase2_chiral),
at the full text width since 2026-11-22 so that the maps are larger (Anouar's request):
(a) three test samples, target and prediction, with MaxMetric; (b) the same draws' input QPI and
the QPI re-simulated from the prediction, with the round-trip r; (c) MaxMetric versus sampling
noise sigma (mean line); (d) r versus sigma (median line, as the text quotes medians; the
sigma = 5 noise control runs below the axis), with the medians for the true Hamiltonian
re-simulated and for different test samples; (e) the sigma = 0 round-trip r
of every test sample against the true energy of its cut, with its median in eight groups of 15
samples, over what a cut chosen at random gives in the same groups (r of each test QPI with the
other maps of its dataset: interquartile range, median dotted; cut_energy.json, "random_cut_test",
by_energy), the simulated counterpart of the r panel of the experiment figures; (f) the energy of
the library entry matched to each sigma = 0 draw, which is the cut of the band the model selected,
against the true energy of the test sample (the numbers of results/paper/cut_energy.json, "test").
The random cut is shown in (e) only: Anouar had its band taken out of (d) on 2026-11-22, and had
(e) and (f) swapped into this order the same day. The four plots of the bottom
row are squares with at most six y ticks (his request of the same day). Until 2026-11-22 the figures
were one column wide and the panels were lettered a, b (MaxMetric), c (round trip), d.
NbSe2 maps show the masked pixels in grey. The examples are sigma = 0 round-trip draws
(dcond64/benchmark/roundtrip_examples_sigma_0.npz, from ``<roundtrip module> --test-examples``),
one per target cluster (panels.select_benchmark_representatives), from the band edge
towards mid-band.

Experimental figures, one per material: NbSe2 (fig6_experiment, main text) and 1T-TaSe2
(figA_tase2_experiment, the cautionary example of the appendix). (a) Each map split at q_x = 0,
the measured input on the left and the QPI re-simulated from the median-r draw on the right, each
half in its own colour window (both maps are C6-symmetric, so half a map shows all of it); below,
that draw. The last column is a bias where the round trip fails. Beside it, against bias: the
round-trip r (median and 10-90 % range of 10 draws, the biases shown in (a) marked, against the
test-set r above and, below, chance: the r of the same measured map with the QPI of the 720 dataset
samples taken blindly, shaded over its interquartile range (IQR, 25-75 %, as for the test set) with the median dotted, from cut_energy.py chance;
there is no threshold for a failed round trip any more, the 0.2 of the earlier figure had no
basis) and the energy of the library entry matched to the draws, which is the cut of the band
the model selected (median and 10-90 % range; NbSe2: the 200 draws of results/paper/cut_energy.json,
1T-TaSe2: the 10 of roundtrip.json), with the line E = eV. For 1T-TaSe2 also the dI/dV spectrum of
the grid with its gap shaded (results/paper/cut_energy.json, from cut_energy.py tase2). Since 1 Dec 2026
(Anouar's request) the strip of maps spans the panels beside it, from the top of b) to the bottom of the
last panel, at the height SPAN_HEIGHT, so that the maps of Fig. 6 (scripts/nbse2_tip/paper_figures.py)
and Fig. 7 (EXPERIMENT_LAYOUT) have the same size; the panels take the width that is left.

Reads stored results only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from panels import format_performance_axis, metric_panel, select_benchmark_representatives
from style import (APS_SC, APS_W, AXIS_LW, FERMI_CMAP, FS_LABEL, FS_LEGEND, FS_PANEL, FS_TICK, GUIDE_LW, NEUTRAL_COLOR,
                   QPI_CMAP, QPI_PERCENTILES, SELECTED_COLOR, SERIES_COLORS, mask_patch, panel_label, save_figure, set_style,
                   show_image, show_split)

from fermidiffusion.benchmark import SIGMAS, draw_file
from fermidiffusion.nbse2.dataset import QPI_EXTENT as NBSE2_EXTENT
from fermidiffusion.nbse2.experiment import CDW_MASK, WINDOW, masks
from fermidiffusion.square_lattice import dispersion

REPO = Path(__file__).resolve().parents[2]
DIM = 64
FULL_RANGE = (0.0, 100.0)       # Fermi surfaces on their whole log scale, as in Figs. 1-2
# NbSe2 (Figs. 4 and 6, run nbse2_tip): scripts/nbse2_tip/paper_figures.py, which uses the functions below
BENCHMARKS = (("square_mirrored", "fig3_square_lattice"),
              ("tase2_chiral", "fig5_tase2"))
# run, title, biases shown (mV), a bias where the round trip fails, working window (mV) or None
# The colour of a run is set by its position here: the nbse2 entry (the earlier NbSe2 run, not drawn here) keeps
# 1T-TaSe2 in the second colour, and scripts/nbse2_tip/paper_figures.py appends nbse2_tip in the third.
EXPERIMENTS = (("nbse2", r"1H-NbSe$_2$", (20, 50, 80), 200, (20, 80)),
               ("tase2_chiral", r"1T-TaSe$_2$", (-342, 18, 288), 198, None))
# file, energy axis (meV) of the cut panel, where its "E = eV" label goes (bias mV, energy meV, alignment),
# where the "chance" label of the r panel goes (bias mV, r, alignment)
EXPERIMENT_FIGURES = {"tase2_chiral": ("figA_tase2_experiment", (-11.5, 4.5), (35.0, -8.5, "left"),
                                       (-775.0, -0.34, "left"))}
CUT_ENERGY = REPO / "results" / "paper" / "cut_energy.json"
RECORD_KEY = {"square_lattice": "square"}      # run folder -> key in cut_energy.json
# Runs where every QPI map has two valid Fermi surfaces, the target and the target shifted by (pi, pi), which
# is the surface of the mirror partner (-t', -t'', -E). MaxMetric is scored against the nearer of the two, the
# example targets are the answer the draw gave, and the selected cut is compared with the true energy in
# absolute value, since the sign of E is not fixed by the QPI. Energies are shown in the sign convention of
# the paper's dispersion, which is minus square_lattice.dispersion.
DEGENERATE_RUNS = ("square_mirrored",)


def cut_record(run: Path) -> dict:
    """The run's own cut_energy.json (square_mirrored writes one) or the record of results/paper."""
    own = run / f"dcond{DIM}" / "cut_energy.json"
    path = own if own.exists() else CUT_ENERGY
    return json.loads(path.read_text()) if path.exists() else {}


def partner(image: np.ndarray) -> np.ndarray:
    return np.roll(image, (image.shape[-2] // 2, image.shape[-1] // 2), axis=(-2, -1))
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
    degenerate = run.name in DEGENERATE_RUNS

    def draws_maxmetric(index):
        with np.load(draw_file(folder / "benchmark", index)) as data:
            values = data["maxmetric"].astype(float)
            return np.maximum(values, data["partner_maxmetric"]) if degenerate else values

    if degenerate:      # each example against the answer its draw gave
        with np.load(draw_file(folder / "benchmark", 0)) as data:
            assert np.allclose(data["maxmetric"][ex["draw"]], ex["maxmetric"])
            other = data["partner_maxmetric"][ex["draw"]].astype(float)
        mirror = other > ex["maxmetric"]
        ex["target"] = np.where(mirror[:, None, None], partner(ex["target"]), ex["target"])
        ex["maxmetric"] = np.maximum(ex["maxmetric"], other)
    rows = np.asarray(select_benchmark_representatives(ex["items"], ex["target"], ex["maxmetric"]), dtype=int)
    quantile = band_quantile(run, ex["items"][rows])
    rows = rows[np.argsort(np.minimum(quantile, 1.0 - quantile))]
    return {"maxmetric": [draws_maxmetric(s) for s in range(len(SIGMAS))],
            "r": [np.asarray(test["sigmas"][str(s)]["r_pred"], dtype=float) for s in SIGMAS],
            "r_true": float(np.median(test["r_true"])), "r_other": float(np.median(test["r_other"])),
            "cut": selected_cut(run, ex), "examples": {k: v[rows] for k, v in ex.items()},
            # r of each test QPI with the other maps of the dataset, taken at random (cut_energy.py chance)
            "random_cut": cut_record(run)["random_cut_test"][RECORD_KEY.get(run.name, run.name)]}


def selected_cut(run: Path, ex: dict) -> dict:
    """Energy of the library entry matched to each sigma = 0 draw and the true energy of its test
    sample, with the median distance in units of the bandwidth (checked against cut_energy.json)."""
    with np.load(run / "dataset" / "test.npz", allow_pickle=False) as data:
        test = {k: data[k] for k in data.files if k in ("energy", "bandwidth", "energy_eV", "bandwidth_eV", "energy_meV",
                                                          "band_min_meV", "band_max_meV")}
    items = ex["items"]
    if "matched_energy_eV" in ex:                       # NbSe2, from half filling
        matched, true, width, unit = 1e3 * ex["matched_energy_eV"], 1e3 * test["energy_eV"][items], \
            1e3 * test["bandwidth_eV"][items], "meV"
    elif "matched_energy_meV" in ex:                    # 1T-TaSe2
        matched, true, unit = ex["matched_energy_meV"], test["energy_meV"][items], "meV"
        width = (test["band_max_meV"] - test["band_min_meV"])[items]
    else:                                               # square lattice: matched = (t', t'', energy), in units of t
        matched, true, width, unit = ex["matched"][:, 2], test["energy"][items], test["bandwidth"][items], "$t$"
    folded = run.name in DEGENERATE_RUNS
    if folded:          # paper sign, and the distance between |E| of the cut and of the sample
        matched, true = -np.asarray(matched), -np.asarray(true)
        error = float(np.median(np.abs(np.abs(matched) - np.abs(true)) / width))
    else:
        error = float(np.median(np.abs(matched - true) / width))
    record = cut_record(run).get("test", {})
    key = RECORD_KEY.get(run.name, run.name)
    if key in record:
        stored = record[key]["median_abs_error_over_W_modulo_partner" if folded else "median_abs_error_over_W"]
        assert np.isclose(error, stored), f"{run.name}: cut_energy.json differs"
    return {"true": np.asarray(true, dtype=float), "matched": np.asarray(matched, dtype=float), "unit": unit,
            "median_error_over_W": error, "folded": folded}


def image_block(fig, spec, rows, captions, title, mask=None):
    """Two rows of three images, ``rows`` = [(label, images, percentiles), ...], with the
    captions above the second row and the title above the first; the NbSe2 ``mask`` applies to
    QPI rows."""
    grid = spec.subgridspec(2, 3, wspace=0.08, hspace=0.22)
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(3)] for i in range(2)])
    for row, (label, images, percentiles) in zip(axes, rows):
        for ax, image in zip(row, images):
            masked = mask is not None and percentiles == QPI_PERCENTILES
            show_image(ax, image, percentiles, mask=mask if masked else None,
                       cmap=QPI_CMAP if percentiles == QPI_PERCENTILES else FERMI_CMAP)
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


def noise_panel(ax, values, label, rng, ylim=(0.0, 1.0), step=0.2, show_x_labels=True, center=np.mean):
    """Fig. 3 metric panel for one d_cond: every value, the mean (or ``center``) and the 5-95 % envelope.
    A square box with a y tick every ``step``."""
    sigma = np.asarray(SIGMAS)
    metric_panel(ax, sigma, values, SERIES_COLORS[0], rf"$d_{{\mathrm{{cond}}}} = {DIM}$", rng, center)
    format_performance_axis(ax, sigma)
    ax.set_ylim(*ylim)
    ax.set_yticks(np.round(np.arange(ylim[0], ylim[1] + 1e-9, step), 2))
    ax.set_box_aspect(1)
    ax.set_ylabel(label, labelpad=1)
    if not show_x_labels:
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlabel("")


def cut_panel(ax, cut: dict, window: tuple | None = None) -> None:
    """Selected cut against the true energy of every test sample, with the line of equality. With ``window``,
    that range of true energies (the measured biases) is shaded and the label moves to the lower right."""
    from matplotlib.ticker import MaxNLocator
    true, matched = cut["true"], cut["matched"]
    bars = ("|", "|") if cut.get("folded") else ("", "")
    if cut.get("folded"):
        true, matched = np.abs(true), np.abs(matched)
    low, high = min(true.min(), matched.min()), max(true.max(), matched.max())
    limits = (low - 0.06 * (high - low), high + 0.06 * (high - low))
    ax.plot(limits, limits, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=(0, (4, 2)), zorder=1)
    ax.scatter(true, matched, s=7, color=SERIES_COLORS[0], alpha=0.7, linewidths=0, zorder=2)
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_box_aspect(1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel(f"{bars[0]}True energy{bars[1]} ({cut['unit']})")
    ax.set_ylabel(f"{bars[0]}Selected cut{bars[1]} ({cut['unit']})", labelpad=1)
    if window is not None:
        ax.axvspan(*window, color=SELECTED_COLOR, alpha=0.22, lw=0, zorder=0)
        ax.text(np.mean(window), 0.97 * limits[1] + 0.03 * limits[0], "measured", ha="center", va="top",
                fontsize=FS_LEGEND, color="0.3", zorder=8)
    x, y, ha, va = (0.96, 0.05, "right", "bottom") if window is not None else (0.06, 0.95, "left", "top")
    ax.text(x, y, "median $|\\Delta E|$\n" + rf"= {cut['median_error_over_W']:.3f}$\,W$", transform=ax.transAxes,
            ha=ha, va=va, fontsize=FS_LEGEND, linespacing=1.1)


def energy_r_panel(ax, cut: dict, r: np.ndarray, random: dict) -> None:
    """Round-trip r of every test sample (sigma = 0) against the true energy of its cut, with the median
    in the record's energy groups, over the random cut in the same groups (IQR, median dotted): the
    simulated counterpart of the r panel of the experiment figure."""
    from matplotlib.ticker import MaxNLocator
    groups = random["by_energy"]
    if cut.get("folded"):       # the record is in the sign of square_lattice.dispersion: mirror it to the paper's
        groups = {**{k: list(reversed(groups[k])) for k in ("p25", "median", "p75")},
                  "energy": [-v for v in reversed(groups["energy"])], "edges": [-v for v in reversed(groups["edges"])]}
    energy, edges = np.asarray(groups["energy"]), np.asarray(groups["edges"])

    def across(values):                          # group values at the group energies, held flat out to both ends
        return np.concatenate([values[:1], values, values[-1:]])

    x = np.concatenate([edges[:1], energy, edges[-1:]])
    ax.fill_between(x, across(groups["p25"]), across(groups["p75"]), color=NEUTRAL_COLOR, alpha=0.30, lw=0, zorder=1)
    ax.plot(x, across(groups["median"]), color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=(0, (1, 1.5)), zorder=1)
    ax.axhline(0.0, color="0.85", lw=GUIDE_LW * 0.7, zorder=0)
    ax.scatter(cut["true"], r, s=5, color=SERIES_COLORS[0], alpha=0.35, linewidths=0, zorder=2)
    member = np.clip(np.digitize(cut["true"], edges[1:-1]), 0, len(energy) - 1)
    median = np.array([np.median(r[member == k]) for k in range(len(energy))])
    ax.plot(energy, median, color=SERIES_COLORS[0], lw=1.0, marker="o", ms=3, zorder=3)
    ax.set_ylim(-1.0, 1.0)
    ax.set_yticks(np.arange(-1.0, 1.01, 0.5))
    ax.set_box_aspect(1)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel(f"True energy ({cut['unit']})")
    ax.set_ylabel(r"QPI fidelity $\mathcal{F}$", labelpad=1)
    ax.grid(True, axis="y", color="0.92", lw=GUIDE_LW * 0.6)
    ax.set_axisbelow(True)
    ax.text(0.96, 0.04, "random cut (IQR)", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_LEGEND,
            color="0.3", zorder=8)


def benchmark_figure(plt, run: Path, stem: Path, measured_window: tuple | None = None) -> dict:
    """The benchmark figure (Fig. 4 layout), its map panels titled by what they show; the caption names the system. With ``measured_window`` (meV), panel (f) shades that range of true
    energies and puts the median-error label in its lower right corner."""
    data = load_benchmark(run)
    mask = masks()[1] if run.name.startswith("nbse2") else None
    ex = data["examples"]
    # heights in inches: the four plots are squares as wide as their columns, and the maps fill their blocks
    left, right, wspace = 0.075, 0.99, 0.50
    side = APS_W * (right - left) / (4 + 3 * wspace)
    maps_height, gap, bottom, top = 2.04, 0.46, 0.40, 0.35
    height = bottom + side + gap + maps_height + top
    fig = plt.figure(figsize=(APS_W, height))
    rows = fig.add_gridspec(2, 1, height_ratios=(maps_height, side), left=left, right=right, bottom=bottom / height,
                            top=1 - top / height, hspace=2 * gap / (maps_height + side))
    maps = rows[0].subgridspec(1, 2, wspace=0.13)
    rng = np.random.default_rng(7)
    image_block(fig, maps[0, 0], [("Target", ex["target"], FULL_RANGE), ("Prediction", ex["prediction"], FULL_RANGE)],
                [rf"$\mathcal{{D}}$={short(v, 3)}" for v in ex["maxmetric"]], "a) Fermi surface")
    image_block(fig, maps[0, 1], [("Input", ex["qpi"], QPI_PERCENTILES),
                                  ("Re-simulated", ex["simulated_qpi"], QPI_PERCENTILES)],
                [rf"$\mathcal{{F}}$={short(v, 2)}" for v in ex["r"]], "b) QPI", mask)

    plots = rows[1].subgridspec(1, 4, wspace=wspace)
    mm_ax, r_ax, energy_ax, cut_ax = (fig.add_subplot(plots[0, k]) for k in range(4))
    noise_panel(mm_ax, data["maxmetric"], r"$\mathcal{D}$", rng)
    noise_panel(r_ax, data["r"], r"QPI fidelity $\mathcal{F}$", rng, ylim=(-0.5, 1.0), step=0.5, center=np.median)
    # labels between the sigma columns, where there are no points
    for value, label, style, x in ((data["r_true"], "true $H$", "-", 2.6), (data["r_other"], "other sample", ":", 0.5)):
        r_ax.axhline(value, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=style, zorder=3)
        r_ax.text(x, value - 0.02, label, ha="center", va="top", fontsize=FS_LEGEND, color=NEUTRAL_COLOR, zorder=8)
    cut_panel(cut_ax, data["cut"], measured_window)
    energy_r_panel(energy_ax, data["cut"], data["r"][0], data["random_cut"])
    for ax, letter in ((mm_ax, "c)"), (r_ax, "d)"), (energy_ax, "e)"), (cut_ax, "f)")):
        panel_label(ax, letter)
    save_figure(fig, stem, bbox_inches=None)
    plt.close(fig)
    return {"examples": [int(i) for i in ex["items"]], "maxmetric": [float(v) for v in ex["maxmetric"]],
            "r": [float(v) for v in ex["r"]], "mean_mm": [float(np.mean(v)) for v in data["maxmetric"]],
            "median_r": [float(np.median(v)) for v in data["r"]], "r_true": data["r_true"],
            "r_other": data["r_other"], "median_cut_error_over_W": data["cut"]["median_error_over_W"]}


def load_experiment(run: Path) -> dict:
    folder = run / f"dcond{DIM}"
    roundtrip = json.loads((folder / "roundtrip.json").read_text())
    with np.load(folder / "experiment" / "c6sym" / "roundtrip_examples.npz", allow_pickle=False) as data:
        ex = {k: data[k] for k in ("bias_mV", "r", "measured_qpi", "simulated_qpi", "sample")}
    rows = roundtrip["experiment"]["c6sym"]
    data = {"examples": ex, "bias": np.array([r["bias_mV"] for r in rows]),
            "r": [np.asarray(r["r"], dtype=float) for r in rows],
            "test_r": np.asarray(roundtrip["test"]["sigmas"][str(SIGMAS[0])]["r_pred"], dtype=float)}
    # the energy of the matched library entry (meV): the cut of the band the model selected
    record = json.loads(CUT_ENERGY.read_text()) if CUT_ENERGY.exists() else {}
    if run.name == "nbse2" and "nbse2_experiment" in record:      # every stored draw
        draws = record["nbse2_experiment"]["draws"][f"dcond{DIM}"]
        assert np.allclose([d["bias_mV"] for d in draws], data["bias"])
        data["energy"] = [1e3 * np.asarray(d["matched_energy_eV"]) for d in draws]
    elif "matched_energy_eV" in rows[0]:
        data["energy"] = [1e3 * np.asarray(r["matched_energy_eV"]) for r in rows]
    else:
        data["energy"] = [np.asarray(r["matched_energy_meV"], dtype=float) for r in rows]
    if run.name == "tase2_chiral":
        data["spectrum"] = record.get("tase2_experiment", {}).get("spectrum")
    # chance level of the round trip: the same measured map against dataset samples taken blindly
    chance = record.get("chance", {}).get(run.name)
    if chance is not None:
        assert np.allclose([c["bias_mV"] for c in chance["rows"]], data["bias"])
        data["chance"] = {key: np.array([c[key] for c in chance["rows"]]) for key in ("p25", "median", "p75")}
    return data


def strip_ratios(shown, failed) -> tuple:
    """Column widths of split_strip: one per shown bias, then a gap and the failed bias if there is one."""
    return (1,) * len(shown) + ((0.12, 1) if failed is not None else ())


def split_strip(fig, spec, data, shown, failed, mask, title):
    """Split measured | re-simulated QPI above the draw, for the biases ``shown`` and ``failed``
    (set apart by a gap, left out when None); the best of ``shown`` framed in gold."""
    ex = data["examples"]
    biases = (*shown, failed) if failed is not None else tuple(shown)
    ratios = strip_ratios(shown, failed)
    grid = spec.subgridspec(2, len(ratios), width_ratios=ratios, wspace=0.06, hspace=0.06)
    picks = [int(np.argmin(np.abs(ex["bias_mV"] - b))) for b in biases]
    best = int(np.argmax([ex["r"][m] for m in picks[:len(shown)]]))
    for column, (bias, m) in enumerate(zip(biases, picks)):
        slot = column if column < len(shown) else len(shown) + 1
        qpi_ax, fermi_ax = fig.add_subplot(grid[0, slot]), fig.add_subplot(grid[1, slot])
        show_split(qpi_ax, ex["measured_qpi"][m], ex["simulated_qpi"][m], mask=mask, seam=(0.17, 1.0))
        if mask is not None:
            nbse2_mask(qpi_ax)
        show_image(fermi_ax, ex["sample"][m], FULL_RANGE, cmap=FERMI_CMAP)
        color = NEUTRAL_COLOR if bias == failed else "black"
        qpi_ax.set_title(f"{bias:.0f} mV".replace("-", "\u2212"), fontsize=FS_LEGEND, pad=1.5, color=color)
        qpi_ax.text(0.5, 0.03, rf"$\mathcal{{F}}$={short(ex['r'][m], 2)}", transform=qpi_ax.transAxes, ha="center", va="bottom",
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
            if title is not None:                   # None: the caller places the title
                qpi_ax.text(-0.17, 1.22, title, transform=qpi_ax.transAxes, ha="left", va="bottom",
                            fontsize=FS_PANEL, fontweight="bold", clip_on=False)
    return biases


def bias_panel(ax, data, color, shown, failed, window, letter, chance_label=None):
    """Round-trip r against bias (median and 10-90 % range of the draws), between two references:
    the test set (band at the top) and a random cut, the r of the same measured map with each
    simulated map of the dataset (shaded over its interquartile range, as the test set, median dotted; the
    axis reaches down to its 25th percentile). ``chance_label`` = (bias, r, alignment) places the
    label of the latter."""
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
    chance = data.get("chance")
    floor = -0.4                                  # lowest tick; lower when the random cuts reach below it
    if chance is not None:
        floor = min(floor, 0.2 * np.floor(chance["p25"].min() / 0.2))
        ax.fill_between(bias, chance["p25"], chance["p75"], color=NEUTRAL_COLOR, alpha=0.30, lw=0, zorder=1)
        ax.plot(bias, chance["median"], color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=(0, (1, 1.5)), zorder=1)
        x, y, align = chance_label or (bias.max() + step * 0.6, chance["p75"][-1] + 0.05, "right")
        ax.text(x, y, "random cut (IQR)", ha=align, va="bottom", fontsize=FS_LEGEND, color="0.3",
                zorder=6)                           # darker than the band, which it may lie on
    ax.errorbar(bias, median, yerr=[median - lo, hi - median], fmt="none", ecolor=color, elinewidth=0.7, zorder=2)
    ax.plot(bias, median, color=color, lw=0.6, alpha=0.6, zorder=2)
    ax.scatter(bias, median, s=9, color=color, zorder=3, linewidths=0)
    ax.set_ylim(floor - 0.05, 1.0)
    ax.set_xlim(bias.min() - step, bias.max() + step)
    for biases, marker_color in ((shown, SELECTED_COLOR), ((failed,) if failed is not None else (), NEUTRAL_COLOR)):
        ax.plot(biases, np.full(len(biases), floor - 0.005), ls="none", marker="^", ms=4, color=marker_color,
                markeredgecolor="0.25", markeredgewidth=0.4, zorder=6)
    q25 = np.percentile(test, 25)
    inside = np.median(test) - q25 > 0.12        # room inside the band, below its median line
    ax.text(bias.min() - step * 0.6, (q25 + np.median(test)) / 2 if inside else q25 - 0.02, "test set (IQR)",
            ha="left", va="center" if inside else "top", fontsize=FS_LEGEND, color=NEUTRAL_COLOR, zorder=6)
    ax.set_ylabel(r"QPI fidelity $\mathcal{F}$")
    ax.set_yticks(np.round(np.arange(floor, 1.01, 0.2), 1))
    ax.grid(True, axis="y", color="0.92", lw=GUIDE_LW * 0.6)
    ax.set_axisbelow(True)
    panel_label(ax, letter)


def energy_panel(ax, data, color, window, letter, limits, label):
    """Energy of the matched library entry against bias: median and 10-90 % range of the draws,
    with the line E = eV."""
    bias, energy = data["bias"], data["energy"]
    median = np.array([np.median(v) for v in energy])
    lo, hi = np.array([np.percentile(v, 10) for v in energy]), np.array([np.percentile(v, 90) for v in energy])
    step = np.median(np.diff(bias))
    if window:
        ax.axvspan(window[0] - step / 2, window[1] + step / 2, color=SELECTED_COLOR, alpha=0.28, lw=0, zorder=0)
    ax.plot(limits, limits, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=(0, (4, 2)), zorder=1)
    ax.text(label[0], label[1], "$E = eV$", ha=label[2], va="center", fontsize=FS_LEGEND, color=NEUTRAL_COLOR,
            zorder=6)
    ax.errorbar(bias, median, yerr=[median - lo, hi - median], fmt="none", ecolor=color, elinewidth=0.7, zorder=2)
    ax.scatter(bias, median, s=9, color=color, zorder=3, linewidths=0)
    ax.set_ylim(*limits)
    ax.set_xlim(bias.min() - step, bias.max() + step)
    ax.set_ylabel("Cut energy (meV)")
    ax.grid(True, axis="y", color="0.92", lw=GUIDE_LW * 0.6)
    ax.set_axisbelow(True)
    panel_label(ax, letter)


def spectrum_panel(ax, spectrum, bias, letter):
    """dI/dV averaged over the cropped region, over its maximum."""
    v, g = np.asarray(spectrum["bias_mV"]), np.asarray(spectrum["didv"])
    ax.plot(v, g / g.max(), color="black", lw=0.8, zorder=2)
    step = np.median(np.diff(bias))
    ax.set_xlim(bias.min() - step, bias.max() + step)
    ax.set_ylim(-0.06, 1.08)
    ax.set_yticks((0.0, 0.5, 1.0))
    ax.set_ylabel("d$I$/d$V$ (norm.)")
    ax.text(np.mean(spectrum["gap_mV"]), 0.5, "gap", ha="center", va="center", fontsize=FS_LEGEND, color="0.35")
    panel_label(ax, letter)


SPAN_LEFT, SPAN_GAP, SPAN_MARGIN = 0.21, 0.12, 0.02     # inches: left of the strip, strip to labels, right edge
SPAN_HEIGHT = 2.75      # inches: the height of the figures whose strip spans the panels, which sets its maps
# experiment figures whose strip spans the panels beside it (experiment_figure's span)
EXPERIMENT_LAYOUT = {"tase2_chiral": dict(span=True)}


def panel_reach(fig, axes) -> tuple:
    """How far the tick and axis labels of ``axes`` reach left and right of their frames (inches)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inches = fig.dpi_scale_trans.inverted()
    frame = axes[0].get_window_extent(renderer).transformed(inches)
    extent = [ax.get_tightbbox(renderer).transformed(inches) for ax in axes]
    return frame.x0 - min(box.x0 for box in extent), max(box.x1 for box in extent) - frame.x1


def span_panels(fig, axes, strip_right: float, gap: float = SPAN_GAP, margin: float = SPAN_MARGIN) -> None:
    """Move the panels beside the strip sideways (inches): their tick and axis labels start ``gap`` right
    of the strip, and their outermost label ends ``margin`` inside the figure. Heights stay."""
    reach_left, reach_right = panel_reach(fig, axes)
    width = fig.get_figwidth()
    x0, x1 = strip_right + gap + reach_left, width - margin - reach_right
    for ax in axes:
        box = ax.get_position()
        ax.set_position((x0 / width, box.y0, (x1 - x0) / width, box.height))


def experiment_figure(plt, key: str, output: Path, span: bool = False) -> dict:
    """One material: the strip of maps (a) and, against bias, the round trip and the selected cut.
    ``span``: the strip's images as tall as the panels beside them, from the top of b) to the bottom of
    the last one, at the height SPAN_HEIGHT, so that the maps of Figs. 6 and 7 have the same size; the
    panels take the width that is left."""
    (_, title, shown, failed, window), color = next(
        (e, c) for e, c in zip(EXPERIMENTS, SERIES_COLORS) if e[0] == key)
    stem, limits, label, chance_label = EXPERIMENT_FIGURES[key]
    data = load_experiment(REPO / "results" / key)
    spectrum = data.get("spectrum")
    panels = 3 if spectrum else 2
    height = SPAN_HEIGHT if span else 2.75 if panels == 2 else 3.3
    width = APS_W
    # the strip's images are squares: 4.318 image widths across for three biases and a failed one (the
    # column widths plus wspace = 0.06 of their mean between them), 2.06 down
    ratios = strip_ratios(shown, failed)
    across = round(sum(ratios) + 0.06 * (len(ratios) - 1) * np.mean(ratios), 3)
    mask = masks()[1] if key.startswith("nbse2") else None
    low, top, titles = 0.37, 0.20, 0.14     # inches: bias axis below, panel labels above, bias titles

    def draw_panels(fig, spec):
        axes = [fig.add_subplot(spec[i, 0]) for i in range(panels)]
        letters = iter(("b)", "c)", "d)"))
        if spectrum:
            spectrum_panel(axes[0], spectrum, data["bias"], next(letters))
        bias_panel(axes[-2], data, color, shown, failed, window, next(letters), chance_label)
        energy_panel(axes[-1], data, color, window, next(letters), limits, label)
        if spectrum:
            axes[-2].set_yticks((-0.4, 0.0, 0.4, 0.8))     # three panels: fewer labels on the short axis
            for ax in axes:
                ax.axvspan(*spectrum["gap_mV"], color=SERIES_COLORS[0], alpha=0.12, lw=0, zorder=0)
        for ax in axes[:-1]:
            ax.tick_params(axis="x", labelbottom=False)
        axes[-1].set_xlabel("Bias (mV)")
        if span and spectrum:           # three panels at SPAN_HEIGHT: shorter than the label on one line
            axes[-1].set_ylabel("Cut energy\n(meV)", linespacing=0.95)
        fig.align_ylabels(axes)
        return axes

    fig = plt.figure(figsize=(width, height))
    if span:
        # inches: the panels run from `low` to `high`; the images fill that height below the bias titles
        left, high = SPAN_LEFT, height - top
        side = (high - titles - low) / 2.06
        strip_right = left + side * across
        strip = fig.add_gridspec(1, 1, left=left / width, right=strip_right / width, top=(high - titles) / height,
                                 bottom=low / height)
        split_strip(fig, strip[0, 0], data, shown, failed, mask, None)
        right = fig.add_gridspec(panels, 1, left=0.66, right=0.985, top=high / height, bottom=low / height,
                                 hspace=0.32)
    else:
        # the strip's width sets the size of its images
        left, right_edge, top = 0.045, 0.555, 0.36
        strip_height = (right_edge - left) * APS_W / across * 2.06
        strip = fig.add_gridspec(1, 1, left=left, right=right_edge, top=1.0 - top / height,
                                 bottom=1.0 - (top + strip_height) / height)
        split_strip(fig, strip[0, 0], data, shown, failed, mask, f"a) {title}")
        right = fig.add_gridspec(panels, 1, left=0.66, right=0.985, top=1.0 - 0.24 / height, bottom=0.40 / height,
                                 hspace=0.32)
    axes = draw_panels(fig, right)
    if span:
        span_panels(fig, axes, strip_right)
        # a) on the line of b), at the strip's left edge (where split_strip puts it otherwise)
        frame = axes[0].get_position()
        fig.text((left - 0.17 * side) / width, frame.y1 + 0.04 * frame.height, f"a) {title}", ha="left",
                 va="bottom", fontsize=FS_PANEL, fontweight="bold")
    save_figure(fig, output / stem, bbox_inches=None)
    plt.close(fig)

    def pick(bias):
        return int(np.argmin(np.abs(data["bias"] - bias)))

    return {f"{b} mV": {"median_r": float(np.median(data["r"][pick(b)])),
                        "median_cut_energy_meV": float(np.median(data["energy"][pick(b)]))}
            for b in ((*shown, failed) if failed is not None else shown)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "figures" / "paper")
    parser.add_argument("--only", nargs="+", metavar="STEM", help="make only these figures, e.g. fig5_tase2")
    args = parser.parse_args()
    plt = set_style()
    summary = {key: benchmark_figure(plt, REPO / "results" / key, args.output / stem) for key, stem in BENCHMARKS
               if not args.only or stem in args.only}
    for key, (stem, *_) in EXPERIMENT_FIGURES.items():
        if not args.only or stem in args.only:
            summary[f"experiment_{key}"] = experiment_figure(plt, key, args.output, **EXPERIMENT_LAYOUT.get(key, {}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
