#!/usr/bin/env python3
"""Figures of the mirrored square-lattice run, from its stored records (results/square_mirrored).

    python scripts/mirrored/figures.py [--run results/square_mirrored] [--output figures/mirrored] [--only NAME ...]

dataset      the ensemble: bands (paper convention, as Fig. 7c) against the paper's box, (t', t'') by split,
             and three mirror pairs of the test set (identical QPI, Fermi surfaces shifted by (pi, pi))
training     denoising loss (as Fig. 8), next to the paper's square-lattice run
fig3         the paper's Fig. 3 for this run (figures/paper/fig3_square_lattice), drawn by
             scripts/paper/paper_figures.benchmark_figure
degeneracy   baselines and degeneracy (figures/appendix/figA_baselines): example maps with their two valid
             answers, diffusion draws and the U-Net output; share of draws in each answer per map; selected cut
             (diffusion) and regressed energy (CNN) against the true energy; MaxMetric to the nearer answer and
             |dE|/W in absolute value against the input noise for diffusion, U-Net and CNN

Energies of the degeneracy figure are in the sign of the paper's dispersion (minus square_lattice.dispersion).

In this repository: dataset and training compare with the earlier square-lattice run (results/square_lattice),
which is not included, so only ``--only fig3 degeneracy`` runs here; these are the paper's figures and need
only files in git.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "paper"), str(REPO / "src")]
from style import (APS_W, FERMI_CMAP, FERMI_PERCENTILES, FS_LEGEND, FS_PANEL, GUIDE_LW, NEUTRAL_COLOR, QPI_CMAP, QPI_PERCENTILES,  # noqa: E402
                   SERIES_COLORS, panel_label, save_figure, set_style, show_image)

from fermidiffusion import square_lattice as sq  # noqa: E402
from fermidiffusion import square_mirrored as sm  # noqa: E402

BLUE, ORANGE, GREEN = SERIES_COLORS
FULL_RANGE = (0.0, 100.0)
PAPER_RUN = REPO / "results" / "square_lattice"


def load(path, keys=None):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


def frame(ax, color=None, lw=0.6):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(lw)
        spine.set_edgecolor(color or "black")


# ------------------------------------------------------------------ dataset ----
def gamma_x_m_gamma(points=240):
    corners = [np.zeros(2), np.array([0.5, 0.0]), np.array([0.5, 0.5]), np.zeros(2)]
    lengths = [np.linalg.norm(b - a) for a, b in zip(corners[:-1], corners[1:])]
    pieces, xs, ticks, x0 = [], [], [0.0], 0.0
    for (a, b), length in zip(zip(corners[:-1], corners[1:]), lengths):
        s = np.linspace(0, 1, int(points * length / sum(lengths)), endpoint=False)
        pieces.append(a + s[:, None] * (b - a))
        xs.append(x0 + s * length)
        x0 += length
        ticks.append(x0)
    k = np.concatenate(pieces + [corners[-1][None]])
    return 2 * np.pi * k[:, 0], 2 * np.pi * k[:, 1], np.concatenate(xs + [np.array([x0])]), ticks


def paper_band(kx, ky, t2, t3):
    """Eq. (8) with t = 1, mu = 0: minus square_lattice.dispersion."""
    return -(2 * (np.cos(kx) + np.cos(ky)) + 4 * t2 * np.cos(kx) * np.cos(ky) + 2 * t3 * (np.cos(2 * kx) + np.cos(2 * ky)))


def dataset_figure(plt, run: Path, out: Path) -> dict:
    parts = {n: load(run / "dataset" / f"{n}.npz") for n in ("train", "validation", "test")}
    report = json.loads((run / "dataset" / "dataset.json").read_text())
    kx, ky, x, ticks = gamma_x_m_gamma()
    fig = plt.figure(figsize=(APS_W, 4.7))
    grid = fig.add_gridspec(2, 1, height_ratios=(1.0, 1.15), hspace=0.75)
    top = grid[0].subgridspec(1, 3, wspace=0.45, width_ratios=(1, 1, 1))
    hop = {n: np.unique(p["hoppings"][:, 1:], axis=0) for n, p in parts.items()}
    mirrored = np.concatenate(list(hop.values()))
    paper = np.unique(np.concatenate([load(PAPER_RUN / "dataset" / f"{n}.npz", ("hoppings",))["hoppings"]
                                      for n in ("train", "validation", "test")]), axis=0)[:, 1:]
    for k, (title, pts, color, center) in enumerate((("a) Paper box", paper, BLUE, (0.4, 0.3)),
                                                     ("b) Mirrored box", mirrored, GREEN, (0.0, 0.0)))):
        ax = fig.add_subplot(top[0, k])
        bands = np.array([paper_band(kx, ky, *p) for p in pts])
        lo, hi = np.percentile(bands, (5, 95), axis=0)
        ax.fill_between(x, lo, hi, color=color, alpha=0.22, lw=0)
        ax.plot(x, paper_band(kx, ky, *center), color=color, lw=1.2)
        ax.axhline(0, color="0.8", lw=GUIDE_LW * 0.7, zorder=0)
        ax.set_xticks(ticks, (r"$\Gamma$", "X", "M", r"$\Gamma$"))
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_ylim(-11, 11)
        ax.set_ylabel("$E/t$")
        ax.set_title(f"{title}, {len(pts)} $H$", loc="left", fontweight="bold")
    ax = fig.add_subplot(top[0, 2])
    for (name, pts), color, marker in zip(hop.items(), (BLUE, ORANGE, GREEN), ("o", "s", "^")):
        ax.scatter(pts[:, 0], pts[:, 1], s=5, color=color, marker=marker, lw=0, label=name)
    ax.add_patch(plt.Rectangle((0, 0), 0.8, 0.6, fill=False, ec=NEUTRAL_COLOR, lw=0.8, ls="--"))
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.65, 0.65)
    ax.set_aspect("equal")
    ax.set_xlabel("$t'$")
    ax.set_ylabel("$t''$")
    ax.set_title("c) Splits by pair", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.05, -0.28), ncol=3, fontsize=FS_LEGEND - 1,
              handletextpad=0.1, columnspacing=0.6)

    # three mirror pairs of the test set: one at E = 0, two at other energies (first pairs in file order)
    test = parts["test"]
    pairs_in_order = list(dict.fromkeys(int(p) for p in test["pair_id"]))

    def row(pair, energy_index):
        return int(np.flatnonzero((test["pair_id"] == pair) & (test["member"] == 0)
                                  & (test["energy_index"] == energy_index))[0])
    # first three test pairs: E = 0, the lowest and the highest band-quantile energy
    pick = [pairs_in_order[k % len(pairs_in_order)] for k in range(3)]
    rows = [row(pick[0], sm.N_ENERGIES), row(pick[1], 0), row(pick[2], sm.N_ENERGIES - 1)]
    pairs = grid[1].subgridspec(1, len(rows), wspace=0.12)
    z = sm.normalized_rows(test["qpi"])
    r_partner = []
    for c, i in enumerate(rows):
        j = int(test["partner"][i])
        cell = pairs[0, c].subgridspec(2, 2, wspace=0.05, hspace=0.12)
        r = float(z[i] @ z[j])
        r_partner.append(r)
        for (a, b), image, pct, label in (((0, 0), test["qpi"][i], QPI_PERCENTILES, "QPI"),
                                          ((0, 1), test["qpi"][j], QPI_PERCENTILES, "QPI"),
                                          ((1, 0), np.log(test["fermi"][i]), FULL_RANGE, "FS"),
                                          ((1, 1), np.log(test["fermi"][j]), FULL_RANGE, "FS")):
            ax = fig.add_subplot(cell[a, b])
            show_image(ax, image, pct, cmap=QPI_CMAP if label == "QPI" else FERMI_CMAP)
            frame(ax)
            if a == 0:
                h, e = test["hoppings"][i if b == 0 else j], test["energy"][i if b == 0 else j]
                ax.set_title(f"$t'$={h[1]:+.2f}, $t''$={h[2]:+.2f}\n$E$={e:+.2f}", fontsize=FS_LEGEND - 1, pad=1.5,
                             linespacing=0.9)
        ax.text(0.0, -0.13, f"QPI partners: $r$={r:.2f}", transform=ax.transAxes, ha="center", va="top",
                fontsize=FS_LEGEND)
    fig.text(0.075, grid[1].get_position(fig).y1 + 0.085, "d) Mirror pairs of the test set: QPI (top) and Fermi "
             "surface (bottom) of $(t', t'', E)$ and $(-t', -t'', -E)$", fontsize=FS_PANEL - 1, fontweight="bold")
    save_figure(fig, out / "mirrored_dataset", bbox_inches="tight")
    plt.close(fig)
    return {"gates": report["gates"], "files": {k: {kk: vv for kk, vv in v.items() if kk != "hamiltonians"}
                                                for k, v in report["files"].items()},
            "example_partner_r": r_partner}


# ----------------------------------------------------------------- training ----
def training_figure(plt, run: Path, out: Path) -> dict:
    path = run / "dcond64" / "training_history.json"
    if not path.exists():
        path = run / "dcond64" / "weights" / "training_history.json"       # during training
    history = json.loads(path.read_text())
    paper = json.loads((PAPER_RUN / "dcond64" / "training_history.json").read_text())
    fig, ax = plt.subplots(figsize=(APS_W * 0.5, 1.9))
    for h, color, label in ((paper, BLUE, "paper square lattice (480 samples)"),
                            (history, GREEN, f"mirrored ({len(history['validation_loss'])} epochs so far)")):
        epochs = np.arange(1, len(h["training_loss"]) + 1)
        ax.plot(epochs, h["training_loss"], color=color, lw=0.8, alpha=0.45)
        ax.plot(epochs, h["validation_loss"], color=color, lw=1.4, label=label)
        if h.get("best_epoch"):
            ax.plot(h["best_epoch"], h["validation_loss"][h["best_epoch"] - 1], "o", ms=4, color=color, mec="white",
                    mew=0.6, zorder=5)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("denoising loss")
    ax.legend(frameon=False, loc="upper right", fontsize=FS_LEGEND, handlelength=1.2)
    save_figure(fig, out / "mirrored_training", bbox_inches="tight")
    plt.close(fig)
    return {"epochs": len(history["validation_loss"]), "best_epoch": history.get("best_epoch"),
            "best_validation_loss": history.get("best_validation_loss"),
            "paper_best_validation_loss": paper.get("best_validation_loss")}


# --------------------------------------------------------------------- Fig. 3 ----
def fig3(plt, run: Path, out: Path) -> dict:
    import paper_figures
    return paper_figures.benchmark_figure(plt, run, REPO / "figures" / "paper" / "fig3_square_lattice")


# --------------------------------------------------------------- degeneracy ----
def _degeneracy_data(run: Path) -> dict:
    model = run / "dcond64"
    test = load(run / "dataset" / "test.npz")
    files = sorted((model / "degeneracy").glob("draws_*.npz"))
    draws = [load(p) for p in files]
    cat = {k: np.concatenate([d[k] for d in draws]) for k in ("predictions", "maxmetric", "partner_maxmetric",
                                                             "dataset_indices", "map_index")}
    matches = load(model / "library_matches.npz")
    base = load(model / "baselines" / "predictions.npz")
    return {"test": test, "draws": cat, "matches": matches, "base": base,
            "analysis": json.loads((model / "analysis.json").read_text())}


def degeneracy_figure(plt, run: Path, out: Path) -> dict:
    from fermidiffusion.metrics import maxmetric

    d = _degeneracy_data(run)
    test, draws, base = d["test"], d["draws"], d["base"]
    target = sm.unit_target(test["fermi"])
    maps = np.unique(draws["map_index"])
    item_of = {m: int(draws["dataset_indices"][draws["map_index"] == m][0]) for m in maps}
    partner_share = {m: float(np.mean(draws["partner_maxmetric"][draws["map_index"] == m]
                                      > draws["maxmetric"][draws["map_index"] == m])) for m in maps}
    # examples: per category (E = 0, other energy) the two maps whose share of partner draws is closest to the
    # median share of that category (a fixed rule, not a choice by eye)
    examples = []
    for zero in (True, False):
        cand = [m for m in maps if bool(test["is_zero"][item_of[m]]) == zero]
        med = np.median([partner_share[m] for m in cand])
        examples += sorted(cand, key=lambda m: (abs(partner_share[m] - med), m))[:2]
    items_b = base["items__degeneracy"]
    row_of = {int(i): k for k, i in enumerate(items_b)}
    n_draws = 5
    fig = plt.figure(figsize=(APS_W, 6.3))
    # the whole width: the maps and the square plots are as large as it allows
    grid = fig.add_gridspec(2, 1, height_ratios=(2.75, 1.0), hspace=0.2, left=0.045, right=0.99)
    top = grid[0].subgridspec(len(examples), 10, wspace=0.05, hspace=0.32,
                              width_ratios=(1, 1, 1, 0.25, *([1] * n_draws), 1)[:10])
    headers = ["input QPI", "answer 1", "answer 2", "", *([""] * n_draws), "U-Net"]
    headers[4 + n_draws // 2] = f"{n_draws} of the 20 diffusion draws"
    for r, m in enumerate(examples):
        i = item_of[m]
        # n_draws of the 20 draws in the proportion of the two answers (the first ones of each, in draw order)
        mine = np.flatnonzero(draws["map_index"] == m)
        in2 = draws["partner_maxmetric"][mine] > draws["maxmetric"][mine]
        n2 = int(round(n_draws * in2.mean()))
        sel = np.sort(np.concatenate([mine[~in2][:n_draws - n2], mine[in2][:n2]]))
        b = row_of[i]
        unet = base["unet_paper__degeneracy"][b]
        images = [(test["qpi"][i], QPI_PERCENTILES, None), (target[i], FULL_RANGE, BLUE), (sm.roll(target[i]), FULL_RANGE, ORANGE)]
        for k in sel:
            mode = ORANGE if draws["partner_maxmetric"][k] > draws["maxmetric"][k] else BLUE
            images.append((draws["predictions"][k], FULL_RANGE, mode))
        images.append((unet, FULL_RANGE, NEUTRAL_COLOR))
        slots = [0, 1, 2, *range(4, 4 + len(sel)), 9]
        for c, (slot, (image, pct, color)) in enumerate(zip(slots, images)):
            ax = fig.add_subplot(top[r, slot])
            show_image(ax, image, pct, cmap=QPI_CMAP if c == 0 else FERMI_CMAP)     # the input QPI, then Fermi surfaces
            frame(ax, color, lw=1.4 if color else 0.6)
            if r == 0:
                ax.set_title(headers[slot] if slot < 9 else "U-Net", fontsize=FS_LEGEND, pad=2)
            if slot == 0:
                e = -test["energy"][i]              # sign of the paper's dispersion
                ax.set_ylabel("$E=0$" if test["is_zero"][i] else f"$E={{{e:+.2f}}}$", fontsize=FS_LEGEND - 1)  # braces: a unary sign on any matplotlib
            if slot == 9:
                mm_t, mm_p = maxmetric(unet.astype(float), target[i]), maxmetric(unet.astype(float), sm.roll(target[i]))
                ax.text(0.5, -0.06, rf"$\mathcal{{D}}$ = {mm_t:.2f}/{mm_p:.2f}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=FS_LEGEND - 1.5)
        ax = fig.add_subplot(top[r, 3])
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"{100 * (1 - partner_share[m]):.0f}% : {100 * partner_share[m]:.0f}%\nof 20 draws",
                ha="center", va="center", fontsize=FS_LEGEND - 1.5, rotation=90)
    fig.text(0.005, 0.915, "a)", fontsize=FS_PANEL, fontweight="bold")

    # energies in the sign of the paper's dispersion, which is minus square_lattice.dispersion
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    bottom = grid[1].subgridspec(1, 4, wspace=0.62)
    shares = np.array([partner_share[m] for m in maps])
    zero_maps = np.array([bool(test["is_zero"][item_of[m]]) for m in maps])
    ax = fig.add_subplot(bottom[0, 0])
    ax.hist([shares[zero_maps], shares[~zero_maps]], bins=np.linspace(0, 1, 11), stacked=True,
            color=[NEUTRAL_COLOR, BLUE], label=["$E=0$", "$E\\neq0$"])
    ax.axvline(0.5, color="black", lw=GUIDE_LW, ls=":")
    ax.set_xlabel("share of draws in answer 2")
    ax.set_ylabel("test maps")
    ax.set_box_aspect(1)
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.legend(frameon=False, fontsize=FS_LEGEND - 1, loc="upper right", handlelength=1, borderaxespad=0.1, ncol=2,
              columnspacing=0.8, handletextpad=0.3)
    panel_label(ax, "b)")

    items = draws["dataset_indices"]
    ax = fig.add_subplot(bottom[0, 1])
    e_true = -test["energy"][items]
    lim = np.array([-1, 1]) * np.abs(e_true).max() * 1.08
    ax.plot(lim, lim, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=(0, (4, 2)))
    ax.plot(lim, -lim, color=NEUTRAL_COLOR, lw=GUIDE_LW, ls=(0, (1, 1.5)))
    ax.scatter(e_true, -d["matches"]["degeneracy_entry"][:, 2], s=3, color=BLUE, alpha=0.25, lw=0, label="diffusion")
    ax.scatter(-test["energy"][items_b], -base["energy_paper__degeneracy"], s=5, color=ORANGE, lw=0, label="CNN")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_box_aspect(1)
    ax.set_xlabel("true $E$ ($t$)")
    ax.set_ylabel("predicted $E$ ($t$)", labelpad=0)
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=3, color=c, label=l) for c, l in ((BLUE, "diffusion"), (ORANGE, "CNN"))]
    ax.legend(handles=handles, frameon=False, fontsize=FS_LEGEND - 1, loc="upper center", bbox_to_anchor=(0.5, 1.0),
              handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    panel_label(ax, "c)")

    analysis = d["analysis"]["sigmas"]
    sigmas = sorted(analysis, key=float)
    x = np.arange(len(sigmas))
    methods = (("diffusion", "diffusion", BLUE, "-"), ("unet_paper", "U-Net", GREEN, "-"),
               ("unet_wide", "U-Net, wide noise", GREEN, "--"), ("cnn_paper", "CNN", ORANGE, "-"),
               ("cnn_wide", "CNN, wide noise", ORANGE, "--"))
    mm_ax, e_ax = fig.add_subplot(bottom[0, 2]), fig.add_subplot(bottom[0, 3])
    for key, label, color, style in methods:
        for ax, metric in ((mm_ax, "mm_nearer_mean"), (e_ax, "dE_modulo_median")):
            if metric in analysis[sigmas[0]][key]:
                ax.plot(x, [analysis[s][key][metric] for s in sigmas], color=color, ls=style, marker="o", ms=2.2, lw=1.0,
                        label=label)
    for ax, ylabel, letter in ((mm_ax, r"$\mathcal{D}$", "d)"), (e_ax, r"$|\Delta E|/W$", "e)")):
        ax.set_xticks(x, [f"{float(v):g}" for v in sigmas], fontsize=FS_LEGEND - 1.5, rotation=60)
        ax.set_xlabel(r"input noise $\sigma$")
        ax.set_ylabel(ylabel, labelpad=1)
        ax.set_box_aspect(1)
        panel_label(ax, letter)
    mm_ax.set_ylim(0, 1)
    e_ax.set_yscale("log")
    e_ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2]))
    e_ax.yaxis.set_major_formatter(ScalarFormatter())
    e_ax.yaxis.set_minor_locator(NullLocator())
    fig.legend(*e_ax.get_legend_handles_labels(), frameon=False, fontsize=FS_LEGEND - 1, loc="upper right",
               bbox_to_anchor=(0.99, 0.065), ncol=5, handlelength=2.2, columnspacing=1.0)
    save_figure(fig, out / "mirrored_degeneracy", bbox_inches="tight")
    appendix = REPO / "figures" / "appendix"
    appendix.mkdir(parents=True, exist_ok=True)
    save_figure(fig, appendix / "figA_baselines", formats=("pdf",), width=APS_W)
    plt.close(fig)
    best_diff = np.maximum(draws["maxmetric"], draws["partner_maxmetric"])
    return {"examples": [int(item_of[m]) for m in examples], "median_share_answer2": float(np.median(shares)),
            "maps_with_both_answers_10_90": float(np.mean((shares >= 0.1) & (shares <= 0.9))),
            "mm_nearer_median_diffusion": float(np.median(best_diff))}


FIGURES = {"dataset": dataset_figure, "training": training_figure, "fig3": fig3, "degeneracy": degeneracy_figure}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=REPO / "results" / "square_mirrored")
    parser.add_argument("--output", type=Path, default=REPO / "figures" / "mirrored")
    parser.add_argument("--only", nargs="+", choices=sorted(FIGURES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt = set_style()
    summary = {}
    for name in args.only or FIGURES:
        summary[name] = FIGURES[name](plt, args.run.resolve(), args.output)
        print(f"{name}: done", flush=True)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
