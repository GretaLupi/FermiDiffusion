"""Appendix figures, from the stored results (d_cond = 64; square lattice, 1H-NbSe2, chiral 1T-TaSe2).

    python scripts/paper/figures.py      # -> figures/appendix/figA_{models,training,examples,controls,experiment}.pdf

Needs results/paper/{statistics,controls,controls_roundtrip}.json, the benchmark draws, the
square-lattice roundtrip.json and the round-trip examples of the measured maps
(``<roundtrip module> --examples``); see README.md for how those are made.
"""

import json
import sys

import numpy as np

from common import DEGENERATE, FIGURES, OUTPUT, REPO, RUNS, draws, nearer_maxmetric, partner, split
from paper_figures import nbse2_mask, short
from style import (APS_SC, APS_W, AXIS_LW, FERMI_CMAP, FERMI_PERCENTILES, FS_LEGEND, FS_PANEL, GUIDE_LW, NEUTRAL_COLOR,
                   QPI_PERCENTILES, SERIES_COLORS, panel_label, save_figure, set_style, show_image, show_split)

from fermidiffusion.nbse2 import dataset as nbse2_dataset, model as nbse2_model
from fermidiffusion.nbse2.experiment import masks
from fermidiffusion.tase2 import dataset as tase2_dataset, lattice, model
from fermidiffusion import square_mirrored as sm

sys.path.insert(0, str(REPO / "dft" / "analysis"))
from ekq_to_tR import reciprocal_vectors  # noqa: E402
from parse_bands import fermi_energy, read_eigenvalues  # noqa: E402

plt = set_style()
BLUE, ORANGE, GREEN, GRAY = *SERIES_COLORS, NEUTRAL_COLOR
SQUARE = "square_mirrored"      # the square-lattice family of the paper: mirror pairs (t', t'') and (-t', -t'')
SYSTEMS = ((SQUARE, "Square lattice"), ("nbse2", r"1H-NbSe$_2$"), ("tase2_chiral", r"1T-TaSe$_2$"))
BAND = masks()[1]


def save(fig, name):
    """Cropped to the content and widened to the width of the canvas (APS_W or APS_SC)."""
    save_figure(fig, FIGURES / name, formats=("pdf",), width=fig.get_figwidth())
    plt.close(fig)


def frame(ax, color=None):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(AXIS_LW)
        if color:
            spine.set_edgecolor(color)


def path(corners, points=240):
    """Straight segments through ``corners`` (fractional k): points, cumulative length, corner positions."""
    lengths = [np.linalg.norm(b - a) for a, b in zip(corners[:-1], corners[1:])]
    pieces, xs, ticks, x0 = [], [], [0.0], 0.0
    for (a, b), length in zip(zip(corners[:-1], corners[1:]), lengths):
        s = np.linspace(0, 1, max(2, int(points * length / sum(lengths))), endpoint=False)
        pieces.append(a + s[:, None] * (b - a))
        xs.append(x0 + s * length)
        x0 += length
        ticks.append(x0)
    return np.concatenate(pieces + [corners[-1][None]]), np.concatenate(xs + [np.array([x0])]), ticks


def band_panel(ax, x, reference, ensemble, ticks, title, ylabel, labels=(r"$\Gamma$", "M", "K", r"$\Gamma$")):
    low, high = np.percentile(ensemble, (5, 95), axis=0)
    ax.fill_between(x, low, high, color=BLUE, alpha=0.2, lw=0, label="ensemble, 5th to 95th percentile")
    ax.plot(x, reference, color=BLUE, lw=1.2, label="model")
    ax.axhline(0, color="0.8", lw=GUIDE_LW * 0.7, zorder=0)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")


def square_splits() -> dict:
    """(t', t'') of the square-lattice Hamiltonians by split, both members of each mirror pair. The plan is
    rebuilt from the generator (square_mirrored.sample_pairs and split_by_pair, same seed), so that the
    train split, kept on Triton only, is not needed; it is checked against the split files that are here."""
    plan = sm.sample_pairs()
    first = plan["member"] == 0
    base = np.array([plan["hoppings"][first & (plan["pair_id"] == p)][0, 1:] for p in range(sm.N_PAIRS)])
    splits = {}
    for name, pairs in sm.split_by_pair(base).items():
        points = np.concatenate([base[pairs], -base[pairs]])
        path = RUNS[SQUARE] / "dataset" / f"{name}.npz"
        if path.exists():
            assert np.array_equal(np.unique(points, axis=0), np.unique(split(SQUARE, name)["hoppings"][:, 1:], axis=0)), \
                f"{path} is not the split of square_mirrored.split_by_pair"
        splits[name] = points
    return splits


def models_figure():
    """(a) chiral TaSe2 band: DFT, model and ensemble spread; (b) NbSe2 band without CDW and its
    spread; (c) square-lattice band at the center of the sampled (t', t'') box and the spread of the
    720 Hamiltonians; (d) square-lattice Hamiltonians by split. Two by two in one column, since 1 Dec
    2026 (Anouar's request; before, four in a row across the page), with the legends as insets in (a)
    and (d)."""
    fig, axes = plt.subplots(2, 2, figsize=(APS_SC, 3.15))
    fig.subplots_adjust(left=0.14, right=0.985, top=0.93, bottom=0.12, wspace=0.42, hspace=0.5)
    axes = axes.ravel()

    # TaSe2 on the k-path of the DFT band calculation (fractional coordinates are shared)
    out = REPO / "dft" / "results"
    k, energies, nbnd = read_eigenvalues(out / "sd_bands2.out")
    ef = fermi_energy(out / "sd_scf2.out")
    crossing = [j for j in range(nbnd) if energies[:, j].min() < ef < energies[:, j].max()][0]
    frac = np.linalg.solve(reciprocal_vectors(out / "sd_bands2.out").T, k[:, :2].T).T
    cart = frac[:, :1] * lattice.B1 + frac[:, 1:2] * lattice.B2
    x = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cart, axis=0), axis=1))])
    corners = [0] + [i for i, f in enumerate(frac) if np.allclose(f, (0.5, 0), atol=1e-3)
                     or np.allclose(f, (1 / 3, 1 / 3), atol=1e-3)] + [len(frac) - 1]
    seeds = [s["model_seed_base"] + i for s in tase2_dataset.SPLITS.values() for i in range(s["n_models"])]
    ensemble = np.array([model.eps(cart, model.perturbed_chiral_hoppings(seed)[0]) for seed in seeds])
    band_panel(axes[0], x, model.eps(cart, model.chiral_hopping_map()), ensemble, [x[i] for i in corners],
               r"a) 1T-TaSe$_2$", "$E$ (meV)")
    dft = 1e3 * (energies[:, crossing] - ef)
    error = model.eps(cart, model.chiral_hopping_map()) - dft
    print(f"chiral model vs DFT band path: rms {np.sqrt(np.mean(error ** 2)):.3f} meV, max {np.abs(error).max():.3f} meV")
    axes[0].plot(x, dft, "o", ms=2.2, mfc="none", mec="black", mew=0.5, label="DFT")

    # NbSe2: primitive band without CDW, from half filling, along Gamma-M-K-Gamma
    corners = [np.zeros(2), np.array([0.5, 0.0])]
    corners += [min(([1 / 3, 1 / 3], [2 / 3, 1 / 3], [1 / 3, 2 / 3]), key=lambda c: abs(np.linalg.norm(
        c[0] * nbse2_model.B1 + c[1] * nbse2_model.B2) - nbse2_model.G_BRAGG / np.sqrt(3)))]
    corners = [np.asarray(c, dtype=float) for c in corners] + [np.zeros(2)]
    kpath, x, ticks = path(corners)

    def from_half_filling(t):
        return nbse2_model.eps(kpath, t) - nbse2_model.Model(t, 0.0).mu

    seeds = sorted({row["model_seed"] for split_name in ("train", "validation", "test")
                    for row in nbse2_dataset.plan(split_name)})
    ensemble = np.array([from_half_filling(nbse2_model.perturbed_hoppings(seed)[0]) for seed in seeds])
    band_panel(axes[1], x, from_half_filling(nbse2_model.hoppings()), ensemble, ticks,
               r"b) 1H-NbSe$_2$", "$E$ (eV)")

    # Square lattice in the sign convention of the paper, Eq. (cuprate) with t = 1 and mu = 0, which is
    # minus square_lattice.dispersion, along Gamma-X-M-Gamma. The line is the center of the (t', t'') box.
    kpath, x, ticks = path([np.zeros(2), np.array([0.5, 0.0]), np.array([0.5, 0.5]), np.zeros(2)])
    kx, ky = 2 * np.pi * kpath[:, 0], 2 * np.pi * kpath[:, 1]

    def square_band(t1, t2, t3):
        return -(2 * t1 * (np.cos(kx) + np.cos(ky)) + 4 * t2 * np.cos(kx) * np.cos(ky)
                 + 2 * t3 * (np.cos(2 * kx) + np.cos(2 * ky)))

    splits = square_splits()
    hoppings = np.concatenate(list(splits.values()))
    assert len(np.unique(hoppings, axis=0)) == 2 * sm.N_PAIRS
    center = (1.0, np.mean(sm.T2_RANGE), np.mean(sm.T3_RANGE))
    band_panel(axes[2], x, square_band(*center), np.array([square_band(1.0, *h) for h in hoppings]), ticks,
               "c) Square lattice", "$E/t$", labels=(r"$\Gamma$", "X", "M", r"$\Gamma$"))

    ax = axes[3]
    for name, color, marker in (("train", BLUE, "o"), ("validation", ORANGE, "s"), ("test", GREEN, "^")):
        ax.scatter(*splits[name].T, s=4, color=color, marker=marker, lw=0, label=name)
    ax.set_xlabel("$t'$", labelpad=1)
    ax.set_ylabel("$t''$", labelpad=-2)
    ax.set_xticks((-0.5, 0.0, 0.5))
    ax.set_yticks((-0.5, 0.0, 0.5), ("−0.5", "0", "0.5"))
    ax.set_title("d) Splits", loc="left", fontweight="bold")     # beside c) Square lattice; the full name is too long

    # legends as insets, at 8 pt: the band panels' in the empty lower right of a), the only panel with all
    # three (the caption gives the percentile range of the shading), and the splits in one row over the top
    # of d), on a white box that lets the points show through
    legend = dict(frameon=False, fontsize=FS_LEGEND + 1, markerscale=1.6, borderpad=0.15, borderaxespad=0.15)
    handles, _ = axes[0].get_legend_handles_labels()
    axes[0].set_ylim(bottom=-15.5)          # room under the band between K and Gamma
    axes[0].legend(handles, ("ensemble", "model", "DFT"), loc="lower right", handlelength=0.8, handletextpad=0.35,
                   labelspacing=0.2, **legend)
    ax.legend(loc="upper center", ncol=3, handlelength=0.5, handletextpad=0.15, columnspacing=0.5,
              **{**legend, "frameon": True, "facecolor": "white", "framealpha": 0.8, "edgecolor": "none",
                 "borderpad": 0.25})
    save(fig, "figA_models")


def training_figure():
    fig, ax = plt.subplots(figsize=(APS_SC, 1.7))
    fig.subplots_adjust(left=0.13, right=0.99)      # the axis over the whole width, labels included
    for (system, title), color in zip(SYSTEMS, (BLUE, ORANGE, GREEN)):
        history = json.loads((RUNS[system] / "dcond64" / "training_history.json").read_text())
        train, validation = np.asarray(history["training_loss"]), np.asarray(history["validation_loss"])
        epochs = np.arange(1, len(train) + 1)
        ax.plot(epochs, train, color=color, lw=0.8, alpha=0.45)
        ax.plot(epochs, validation, color=color, lw=1.4, label=title)
        best = int(history["best_epoch"])
        ax.plot(best, validation[best - 1], "o", ms=4, color=color, mec="white", mew=0.6, zorder=5)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("denoising loss")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.1)
    save(fig, "figA_training")


# Several draws can share the D of a percentile (square lattice: 3 at the 50th, 6 at the 90th; NbSe2: draws 170
# and 220 at the 90th). The paper's figure was made with numpy's default, unstable sort, whose order among ties
# depends on the build. A stable sort gives the paper's draws for the square lattice; the one tie where the paper
# shows another draw, of the same D, is listed here.
PAPER_TIES = {"nbse2": {90: 220}}


def examples_figure():
    """Draws at the 10th, 50th and 90th percentile of MaxMetric (sigma = 0)."""
    percentiles = (10, 50, 90)
    fig = plt.figure(figsize=(APS_W, 2.62))
    outer = fig.add_gridspec(1, 3, wspace=0.12, left=0.028, right=0.995, bottom=0.02, top=0.84)
    for col, ((system, title), letter) in enumerate(zip(SYSTEMS, "abc")):
        archive = draws(system)
        values = nearer_maxmetric(system, archive)
        if system in DEGENERATE:        # the target shown is the valid answer the draw gave
            mirror = archive["partner_maxmetric"] > archive["maxmetric"]
            archive["targets"] = np.where(mirror[:, None, None], partner(archive["targets"]), archive["targets"])
        order = np.argsort(values, kind="stable")     # draws with equal D in index order, on any numpy
        picks = [order[int(round(p / 100 * (len(values) - 1)))] for p in percentiles]
        for j, p in enumerate(percentiles):          # the tied draw the paper shows, where it is another one
            shown = PAPER_TIES.get(system, {}).get(p)
            if shown is not None:
                assert values[shown] == values[picks[j]], (system, p, shown)
                picks[j] = shown
        grid = outer[col].subgridspec(3, 3, wspace=0.05, hspace=0.05)
        for j, (p, index) in enumerate(zip(percentiles, picks)):
            for row, (key, label) in enumerate((("qpis", "QPI"), ("targets", "Target"), ("predictions", "Prediction"))):
                ax = fig.add_subplot(grid[row, j])
                if key == "qpis":
                    masked = system == "nbse2"
                    show_image(ax, archive[key][index], mask=BAND if masked else None)
                    if masked:
                        nbse2_mask(ax)
                    ax.set_title(rf"{p}th, $\mathcal{{D}}$ = {short(values[index], 2)}", fontsize=FS_LEGEND - 1, pad=2)
                else:
                    show_image(ax, archive[key][index], FERMI_PERCENTILES, cmap=FERMI_CMAP)
                frame(ax)
                if j == 0 and col == 0:
                    ax.set_ylabel(label, fontsize=FS_LEGEND)
        fig.text(outer[col].get_position(fig).x0, 0.93, f"{letter}) {title}", fontweight="bold", fontsize=FS_PANEL,
                 va="bottom")
    save(fig, "figA_examples")


def controls_figure(controls, roundtrip, reference):
    """(a) MaxMetric, mean and standard error; (b) round-trip r, median and interquartile range,
    with the benchmark's medians for the true Hamiltonian and for other test samples. The QPI of
    another Hamiltonian is scored against the target (a) and the QPI (b) of the sample itself."""
    guidance = (0, 1, 2, 3, 5, 8)
    matched = dict(color=BLUE, marker="o", ms=4, lw=1.4, capsize=0, mec="white", mew=0.6, label="matched QPI")
    other = dict(color=ORANGE, marker="s", ms=4, ls="none", capsize=0, mec="white", mew=0.6,
                 label="QPI of another Hamiltonian")
    fig, (mm_ax, r_ax) = plt.subplots(1, 2, figsize=(APS_SC, 1.95))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.33, top=0.88, wspace=0.5)

    s = controls[SQUARE]["stats"]
    mm_ax.errorbar(guidance, [s[f"w{w}"]["mean"] for w in guidance], yerr=[s[f"w{w}"]["sem"] for w in guidance],
                   **matched)
    mm_ax.errorbar([3], [s["shuffled_own"]["mean"]], yerr=[s["shuffled_own"]["sem"]], **other)
    mm_ax.set_ylabel(r"$\mathcal{D}$")
    mm_ax.set_ylim(0, 1.0)

    def quartiles(key):
        q = roundtrip["stats"][key]
        return q["median"], q["median"] - q["q25"], q["q75"] - q["median"]

    median, below, above = zip(*(quartiles(f"w{w}") for w in guidance))
    r_ax.errorbar(guidance, median, yerr=(below, above), **matched)
    median, below, above = quartiles("shuffled_own")
    r_ax.errorbar([3], [median], yerr=([below], [above]), **other)
    # reference lines as in panel (d) of the benchmark figures, labelled where there are no points
    for key, label, style, va, shift in (("r_true", "true $H$", "-", "bottom", 0.02),
                                         ("r_other", "other sample", ":", "top", -0.02)):
        value = float(np.median(reference["test"][key]))
        r_ax.axhline(value, color=GRAY, lw=GUIDE_LW, ls=style, zorder=1)
        r_ax.text(8.3, value + shift, label, ha="right", va=va, fontsize=FS_LEGEND, color=GRAY)
    r_ax.set_ylabel(r"QPI fidelity $\mathcal{F}$")
    r_ax.set_ylim(-0.4, 1.2)
    r_ax.set_yticks((0.0, 0.5, 1.0))

    for ax, letter in ((mm_ax, "a)"), (r_ax, "b)")):
        ax.set_xticks(guidance)
        ax.set_xlabel("guidance scale $w$")
        panel_label(ax, letter)
    fig.legend(*mm_ax.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, handletextpad=0.35,
               columnspacing=1.5, borderaxespad=0.2)
    save_figure(fig, FIGURES / "figA_controls", formats=("pdf",), bbox_inches=None)
    plt.close(fig)


def experiment_figure(columns=7, rows=2):
    """Measured inputs split with the QPI re-simulated from their median-r draw: for each material
    a full grid of ``columns`` x ``rows`` biases, spread evenly over its range (ends included)."""
    blocks = []
    for system, title in SYSTEMS[1:]:
        with np.load(RUNS[system] / "dcond64" / "experiment" / "c6sym" / "roundtrip_examples.npz") as data:
            ex = {k: data[k] for k in ("bias_mV", "r", "measured_qpi", "simulated_qpi")}
        order = np.argsort(ex["bias_mV"])
        shown = order[np.unique(np.rint(np.linspace(0, len(order) - 1, min(columns * rows, len(order)))).astype(int))]
        print(title, "biases shown (mV):", " ".join(f"{b:.0f}" for b in ex["bias_mV"][shown]))
        blocks.append((system, title, ex, shown))
    # the height makes the maps, which it limits, as large as the width allows
    fig = plt.figure(figsize=(APS_W, 7.34 / columns * rows * len(blocks) + 0.5))
    outer = fig.add_gridspec(len(blocks), 1, hspace=0.16, left=0.004, right=0.996, bottom=0.01, top=0.95)
    for b, ((system, title, ex, shown), letter) in enumerate(zip(blocks, "ab")):
        grid = outer[b].subgridspec(rows, columns, wspace=0.05, hspace=0.3)
        for n, m in enumerate(shown):
            ax = fig.add_subplot(grid[divmod(n, columns)])
            mask = BAND if system == "nbse2" else None
            show_split(ax, ex["measured_qpi"][m], ex["simulated_qpi"][m], mask=mask, seam=(0.22, 1.0))
            if mask is not None:
                nbse2_mask(ax)
            frame(ax)
            ax.set_title(f"{ex['bias_mV'][m]:.0f} mV".replace("-", "−"), fontsize=FS_LEGEND - 1, pad=1.5)
            ax.text(0.5, 0.03, rf"$\mathcal{{F}}$={short(ex['r'][m], 2)}", transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=FS_LEGEND - 1, color="white", zorder=5)
        top = grid[0, 0].get_position(fig)
        fig.text(top.x0, top.y1 + 0.032, f"{letter}) {title}", fontweight="bold", fontsize=FS_PANEL, va="bottom")
    save(fig, "figA_experiment")


if __name__ == "__main__":
    models_figure()
    training_figure()
    examples_figure()
    controls_figure(*(json.loads(p.read_text()) for p in (
        OUTPUT / "controls.json", OUTPUT / f"controls_roundtrip_{SQUARE}.json",
        RUNS[SQUARE] / "dcond64" / "roundtrip.json")))
    experiment_figure()
    print("figures in", FIGURES)
