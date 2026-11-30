#!/usr/bin/env python3
"""The nbse2_tip run (NbSe2 trained with the QPI seen through a tip at a random height) against the nbse2 run.

    python scripts/nbse2_tip/compare.py prepare [--workers N] [--run R]  # round-trip examples through the tip (CPU)
    python scripts/nbse2_tip/compare.py records [--run R]                # results/R/dcond64/{cut_energy,comparison}.json
    python scripts/nbse2_tip/compare.py figures [--run R]                # figures/R/

R is nbse2_tip (default) or nbse2_tip4. Both share the test sets, so nbse2_tip4 uses the controls of nbse2_tip
(results/nbse2_tip4/controls is a copy: chance on the measured maps against the nbse2_tip dataset, and the nbse2
model's round trip through the tip).

prepare   roundtrip_examples for the test set (sigma = 0, each map at its own height) and the measured maps (at the
          grid height of roundtrip.json), and for the nbse2 model's measured draws at the height of its control
records   the run's own cut_energy.json (test-set cut error, random-cut reference, chance on the measured maps), the
          cut selected by all 200 draws of every measured map, and comparison.json with every number of the report
figures   fig4_nbse2_tip and fig6_experiment_tip (the paper's Figs. 4 and 6 for this run) and comparison (both models)

In this repository: the parts that compare with the earlier NbSe2 model without the tip (results/nbse2, the
"nbse2" entries of comparison.json and the control of prepare) need that run, which is not included; its
numbers are kept in the stored records. The records the paper uses (cut_energy.json, all_draw_cuts.json and the
round-trip examples of nbse2_tip) are in git.

The measured maps are scored with the plain round-trip r and with the angular r (radial profile removed), because
the tip gives every map a similar radial envelope that raises the plain r of unrelated maps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "paper"), str(REPO / "src")]

OLD = REPO / "results" / "nbse2"


def use_run(name: str) -> None:
    """Point RUN, FIGURES and CONTROL at run ``name``."""
    global RUN, FIGURES, CONTROL
    RUN, FIGURES = REPO / "results" / name, REPO / "figures" / name
    CONTROL = RUN / "controls" / "nbse2_model_roundtrip.json"


use_run("nbse2_tip")
WINDOW = (20.0, 80.0)
ENERGY_GROUPS = 8


def load(path, keys=None) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


# --------------------------------------------------------------------------- prepare
def prepare(workers: int | None) -> None:
    from fermidiffusion.nbse2.roundtrip import Library, _with_pool
    from fermidiffusion.nbse2.tip import experiment_examples, test_examples

    print(_with_pool(workers, lambda pool: test_examples(RUN, 64, Library(pool), pool)))
    print(experiment_examples(RUN, 64))
    control = RUN / "controls" / "nbse2_model_roundtrip_examples.npz"
    if not control.exists():     # the nbse2 model's draws: the same for every tip run
        print(experiment_examples(RUN, 64, roundtrip_file="../controls/nbse2_model_roundtrip.json",
                                  posterior=OLD / "dcond64" / "experiment" / "c6sym" / "posterior.npz", output=control))


# --------------------------------------------------------------------------- records
def test_errors() -> dict:
    """cut_energy.test_errors for this run: |E_matched - E_true| / W of the sigma = 0 draw of each test map."""
    test = load(RUN / "dataset" / "test.npz", ("energy_eV", "bandwidth_eV", "tip_height_A"))
    ex = load(RUN / "dcond64" / "benchmark" / "roundtrip_examples_sigma_0.npz", ("items", "matched_energy_eV"))
    items, matched = ex["items"], ex["matched_energy_eV"]
    true, width = test["energy_eV"][items], test["bandwidth_eV"][items]
    error = np.abs(matched - true) / width
    rng = np.random.default_rng(0)
    chance = np.concatenate([np.abs(true[rng.permutation(len(true))] - true) / width for _ in range(200)])
    z = test["tip_height_A"][items]
    return {"n": len(items), "energy_unit": "eV", "median_abs_error_over_W": float(np.median(error)),
            "p90_abs_error_over_W": float(np.percentile(error, 90)), "fraction_within_0p05_W": float(np.mean(error < 0.05)),
            "pearson_matched_true": float(np.corrcoef(matched, true)[0, 1]),
            "chance_median_abs_error_over_W": float(np.median(chance)),
            "median_abs_error_over_W_by_height": {f"{lo:g}-{hi:g} A": float(np.median(error[(z >= lo) & (z < hi)]))
                                                  for lo, hi in ((0, 2), (2, 4), (4, 6))},
            "items": [int(i) for i in items], "abs_error_over_W": [float(v) for v in error]}


def random_cut_test() -> dict:
    """cut_energy.random_cut_test_sets for this run: r between each test map and every other map of the dataset,
    leaving out the map itself and the other copy of its sample."""
    from fermidiffusion.nbse2.experiment import masks

    band = masks()[1]

    def unit(maps):
        flat = maps[:, band].astype(float)
        flat = flat - flat.mean(axis=1, keepdims=True)
        return flat / np.linalg.norm(flat, axis=1, keepdims=True)

    splits = [load(RUN / "dataset" / f"{s}.npz", ("qpi", "sample_seed", "energy_eV"))
              for s in ("train", "validation", "test")]
    test = splits[-1]
    pool_seed = np.concatenate([s["sample_seed"] for s in splits])
    r = unit(test["qpi"]) @ unit(np.concatenate([s["qpi"] for s in splits])).T
    others = test["sample_seed"][:, None] != pool_seed[None, :]
    p5, p25, p50, p75, p95 = (float(v) for v in np.percentile(r[others], (5, 25, 50, 75, 95)))
    energy = 1e3 * test["energy_eV"]
    groups = np.array_split(np.argsort(energy), ENERGY_GROUPS)
    quartiles = np.array([np.percentile(r[g][others[g]], (25, 50, 75)) for g in groups])
    edges = [float(energy.min())] + [float((energy[a[-1]] + energy[b[0]]) / 2) for a, b in zip(groups[:-1], groups[1:])] \
        + [float(energy.max())]
    return {"n_test": len(test["qpi"]), "n_pool": len(pool_seed), "p5": p5, "p25": p25, "median": p50, "p75": p75,
            "p95": p95, "by_energy": {"unit": "meV", "edges": edges, "samples_per_group": [len(g) for g in groups],
                                      "energy": [float(np.median(energy[g])) for g in groups],
                                      "p25": quartiles[:, 0].tolist(), "median": quartiles[:, 1].tolist(),
                                      "p75": quartiles[:, 2].tolist()}}


def all_draw_cuts(posterior: Path) -> list[dict]:
    """The energy of the library entry matched to every draw of every measured map (the selected cut)."""
    from fermidiffusion.nbse2.roundtrip import Library, _with_pool

    data = load(posterior, ("samples", "map_index", "bias_mV"))

    def task(pool):
        library = Library(pool)
        energy = np.array([e[2] for e in library.entries])
        return [{"bias_mV": float(b), "matched_energy_eV": energy[[library.match(s)[0] for s in
                                                                   data["samples"][data["map_index"] == i]]].tolist()}
                for i, b in enumerate(data["bias_mV"])]

    return _with_pool(None, task)


def summary_rows(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"median": float(np.median(values)), "p25": float(np.percentile(values, 25)),
            "p75": float(np.percentile(values, 75))}


def records() -> dict:
    """comparison.json: the key nbse2_tip stands for the run being compared (RUN), nbse2 for the paper's model."""
    from fermidiffusion.benchmark import SIGMAS, draw_file
    from fermidiffusion.nbse2.tip import FIXED_HEIGHTS, fixed_height_file

    chance = json.loads((RUN / "controls" / "chance_measured.json").read_text())["rows"]
    cut = {"test": {RUN.name: test_errors()}, "random_cut_test": {RUN.name: random_cut_test()},   # keyed as pf.cut_record reads
           "chance": {RUN.name: {"rows": chance}}}
    (RUN / "dcond64" / "cut_energy.json").write_text(json.dumps(cut, indent=1) + "\n")

    draws_path = RUN / "dcond64" / "experiment" / "c6sym" / "all_draw_cuts.json"
    if not draws_path.exists():
        draws_path.write_text(json.dumps(all_draw_cuts(draws_path.parent / "posterior.npz")) + "\n")
    new_cuts = json.loads(draws_path.read_text())
    old_cuts = json.loads((REPO / "results" / "paper" / "cut_energy.json").read_text())["nbse2_experiment"]["draws"]["dcond64"]

    rt_new = json.loads((RUN / "dcond64" / "roundtrip.json").read_text())
    rt_old = json.loads((OLD / "dcond64" / "roundtrip.json").read_text())
    control = json.loads(CONTROL.read_text())
    heights = rt_new["experiment"]["c6sym_heights"]
    old_test = cut_record_test("nbse2")
    out = {
        "benchmark_mean_mm": {
            "nbse2": [float(load(draw_file(OLD / "dcond64" / "benchmark", k))["maxmetric"].mean()) for k in range(4)],
            "nbse2_tip": [float(load(draw_file(RUN / "dcond64" / "benchmark", k))["maxmetric"].mean()) for k in range(4)],
            "sigmas": list(SIGMAS)},
        "fixed_height_mm": {
            name: {f"{z:g}": {"mean": float(m.mean()), "sem": float(m.std(ddof=1) / np.sqrt(len(m))),
                              "median": float(np.median(m))}
                   for z, m in ((z, load(fixed_height_file(folder, k))["maxmetric"])
                                for k, z in enumerate(FIXED_HEIGHTS))}
            # the nbse2 model on the fixed-height test set, which both tip runs share: drawn once, in nbse2_tip
            for name, folder in (("nbse2", REPO / "results" / "nbse2_tip" / "dcond64" / "benchmark_z_nbse2"),
                                 ("nbse2_tip", RUN / "dcond64" / "benchmark_z"))},
        "test_roundtrip_sigma0": {
            "nbse2": {"r_pred_median": float(np.median(rt_old["test"]["sigmas"]["0.0"]["r_pred"])),
                      "r_true_median": float(np.median(rt_old["test"]["r_true"])),
                      "r_other_median": float(np.median(rt_old["test"]["r_other"]))},
            "nbse2_tip": {"r_pred_median": float(np.median(rt_new["test"]["sigmas"]["0.0"]["r_pred"])),
                          "r_pred_angular_median": float(np.median(rt_new["test"]["sigmas"]["0.0"]["r_pred_angular"])),
                          "r_true_median": float(np.median(rt_new["test"]["r_true"])),
                          "r_true_angular_median": float(np.median(rt_new["test"]["r_true_angular"])),
                          "r_other_median": float(np.median(rt_new["test"]["r_other"])),
                          "r_other_angular_median": float(np.median(rt_new["test"]["r_other_angular"]))}},
        "test_cut_error_over_W": {"nbse2": old_test["median_abs_error_over_W"],
                                  "nbse2_tip": cut["test"][RUN.name]["median_abs_error_over_W"],
                                  "nbse2_tip_by_height": cut["test"][RUN.name]["median_abs_error_over_W_by_height"]},
        "grid_height_A": {"nbse2_tip": heights["tip_height_A"], "nbse2_model_control": control["tip_height_A"]},
        "median_r_by_height": {"nbse2_tip": heights["median_r_by_height"],
                               "nbse2_tip_angular": heights["median_r_angular_by_height"],
                               "nbse2_model_control": control["median_r_by_height"],
                               "nbse2_model_control_angular": control["median_r_angular_by_height"],
                               "heights_A": heights["heights_A"]},
        "measured": []}
    for i, row in enumerate(heights["rows"]):
        c, o = control["rows"][i], rt_old["experiment"]["c6sym"][i]
        assert np.isclose(row["bias_mV"], c["bias_mV"]) and np.isclose(row["bias_mV"], o["bias_mV"])
        out["measured"].append({
            "bias_mV": row["bias_mV"],
            "r": {"nbse2_paper": summary_rows(o["r"]), "nbse2_tip_forward": summary_rows(c["r"]),
                  "nbse2_tip": summary_rows(row["r"])},
            "r_angular": {"nbse2_z0": summary_rows(c["r_angular_by_height"][0]),
                          "nbse2_tip_forward": summary_rows(c["r_angular"]), "nbse2_tip": summary_rows(row["r_angular"])},
            "chance": {k: chance[i][k] for k in ("median", "p25", "p75", "p95", "angular_median", "angular_p95")},
            "cut_meV": {"nbse2": summary_rows(1e3 * np.asarray(old_cuts[i]["matched_energy_eV"])),
                        "nbse2_tip": summary_rows(1e3 * np.asarray(new_cuts[i]["matched_energy_eV"]))}})
    (RUN / "dcond64" / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def cut_record_test(key: str) -> dict:
    return json.loads((REPO / "results" / "paper" / "cut_energy.json").read_text())["test"][key]


# --------------------------------------------------------------------------- figures
def comparison_figure(plt, data: dict) -> None:
    from style import (APS_W, GUIDE_LW, NEUTRAL_COLOR, SELECTED_COLOR, SERIES_COLORS, panel_label, save_figure)

    old_c, new_c = NEUTRAL_COLOR, SERIES_COLORS[0]
    fig, axes = plt.subplots(2, 3, figsize=(APS_W, 4.3))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.11, top=0.9, wspace=0.42, hspace=0.55)
    (z_ax, s_ax, cut_ax), (r_ax, a_ax, e_ax) = axes

    for name, color, label in (("nbse2", old_c, "current model"), ("nbse2_tip", new_c, "tip model")):
        rows = data["fixed_height_mm"][name]
        zs = [float(z) for z in rows]
        z_ax.errorbar(zs, [rows[z]["mean"] for z in rows], yerr=[rows[z]["sem"] for z in rows], color=color, marker="o",
                      ms=3.5, lw=1.3, capsize=0, label=label)
        s_ax.plot(range(4), data["benchmark_mean_mm"][name], "o-", color=color, ms=3.5, lw=1.3, label=label)
    z_ax.set(xlabel=r"tip height $z$ (Å)", ylabel="mean MaxMetric", ylim=(0, 1), xticks=(0, 2, 4, 6))
    z_ax.set_title("fixed-height test set", fontsize=8, pad=3)
    s_ax.set(xticks=range(4), xticklabels=[f"{s:g}" for s in data["benchmark_mean_mm"]["sigmas"]], xlabel=r"$\sigma$",
             ylabel="mean MaxMetric", ylim=(0, 1))
    s_ax.set_title("own test set", fontsize=8, pad=3)
    z_ax.legend(frameon=False, fontsize=7, loc="lower left")

    bias = np.array([m["bias_mV"] for m in data["measured"]])

    def band(ax, key_lo, key_mid, key_hi, source="chance"):
        lo = np.array([m[source][key_lo] for m in data["measured"]]) if key_lo else None
        mid = np.array([m[source][key_mid] for m in data["measured"]])
        hi = np.array([m[source][key_hi] for m in data["measured"]])
        if lo is not None:
            ax.fill_between(bias, lo, hi, color=NEUTRAL_COLOR, alpha=0.2, lw=0)
        else:
            ax.plot(bias, hi, ":", color=NEUTRAL_COLOR, lw=GUIDE_LW)
        ax.plot(bias, mid, "-", color=NEUTRAL_COLOR, lw=GUIDE_LW)

    def series(ax, field, key, color, label, style="o-"):
        rows = [m[field][key] for m in data["measured"]]
        med = np.array([r["median"] for r in rows])
        ax.errorbar(bias, med, yerr=[med - [r["p25"] for r in rows], [r["p75"] for r in rows] - med], fmt=style,
                    color=color, ms=3, lw=1.1, capsize=0, label=label)

    z_old, z_new = data["grid_height_A"]["nbse2_model_control"], data["grid_height_A"]["nbse2_tip"]
    band(r_ax, "p25", "median", "p75")
    series(r_ax, "r", "nbse2_paper", old_c, "current, no tip", "s--")
    series(r_ax, "r", "nbse2_tip_forward", old_c, f"current, tip $z$={z_old:g} Å")
    series(r_ax, "r", "nbse2_tip", new_c, f"tip model, $z$={z_new:g} Å")
    r_ax.set(ylabel="round-trip $r$", ylim=(-1.1, 1.0))
    r_ax.set_title("measured maps, plain $r$", fontsize=8, pad=3)
    r_ax.legend(frameon=False, fontsize=6, loc="lower center", handlelength=1.2, borderaxespad=0.2)

    band(a_ax, None, "angular_median", "angular_p95")
    series(a_ax, "r_angular", "nbse2_z0", old_c, "current, no tip", "s--")
    series(a_ax, "r_angular", "nbse2_tip", new_c, "tip model")
    a_ax.set(ylabel="angular round-trip $r$", ylim=(-0.6, 1.0))
    a_ax.set_title("radial profile removed", fontsize=8, pad=3)

    for ax in (r_ax, a_ax, e_ax):
        ax.axvspan(*WINDOW, color=SELECTED_COLOR, alpha=0.25, lw=0, zorder=0)
        ax.axhline(0, color=NEUTRAL_COLOR, lw=0.5, ls=":")
        ax.set_xlabel("bias (mV)")
    series(e_ax, "cut_meV", "nbse2", old_c, "current model", "s--")
    series(e_ax, "cut_meV", "nbse2_tip", new_c, "tip model")
    e_ax.plot(bias, bias, ":", color=NEUTRAL_COLOR, lw=GUIDE_LW)
    e_ax.set(ylabel="selected cut (meV)")
    e_ax.set_title("cut selected by the draws", fontsize=8, pad=3)

    cut = data["test_cut_error_over_W"]
    labels = ["current", "tip model"] + [f"tip, $z$ {k.replace(' A', '')} Å" for k in cut["nbse2_tip_by_height"]]
    values = [cut["nbse2"], cut["nbse2_tip"]] + list(cut["nbse2_tip_by_height"].values())
    cut_ax.bar(range(len(values)), values, color=[old_c, new_c] + [new_c] * 3, alpha=0.85)
    cut_ax.set_xticks(range(len(values)), labels, rotation=35, ha="right", fontsize=6.5)
    cut_ax.set(ylabel=r"median $|\Delta E|/W$")
    cut_ax.set_title("test set: selected cut", fontsize=8, pad=3)
    for ax, letter in zip(axes.ravel(), "abcdef"):
        panel_label(ax, letter + ")")
    save_figure(fig, FIGURES / "comparison")
    plt.close(fig)


def figures() -> None:
    import paper_figures as pf
    from style import set_style

    plt = set_style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    label = {"nbse2_tip": "tip model", "nbse2_tip4": "tip model, 4 maps"}[RUN.name]
    print(json.dumps(pf.benchmark_figure(plt, RUN, rf"NbSe$_2$, {label}", FIGURES / f"fig4_{RUN.name}"), indent=1))
    # biases spread over the whole range, 90 mV apart, and no working window: the tip model passes the
    # random-cut test from 20 to 350 mV (it still fails at -10, 110 and 380 mV, visible in panel b)
    pf.EXPERIMENTS = pf.EXPERIMENTS + ((RUN.name, rf"1H-NbSe$_2$, {label}", (50, 140, 230, 320), None, None),)
    # the cut axis reaches 600 meV: the tip model selects cuts near the top of the band at some biases
    stem = {"nbse2_tip": "fig6_experiment_tip", "nbse2_tip4": "fig6_experiment_tip4"}[RUN.name]
    pf.EXPERIMENT_FIGURES[RUN.name] = (stem, (-290.0, 600.0), (300.0, 230.0, "right"),
                                          (398.0, 0.24, "right"))
    pf.CUT_ENERGY = RUN / "dcond64" / "cut_energy.json"     # chance on the measured maps against this run's dataset
    load = pf.load_experiment

    def load_all_draws(run):        # the selected cut of all 200 draws of every map, as the paper's Fig. 6
        data = load(run)
        draws = json.loads((RUN / "dcond64" / "experiment" / "c6sym" / "all_draw_cuts.json").read_text())
        assert np.allclose([d["bias_mV"] for d in draws], data["bias"])
        data["energy"] = [1e3 * np.asarray(d["matched_energy_eV"]) for d in draws]
        return data

    pf.load_experiment = load_all_draws
    print(json.dumps(pf.experiment_figure(plt, RUN.name, FIGURES), indent=1))
    pf.load_experiment = load
    comparison_figure(plt, json.loads((RUN / "dcond64" / "comparison.json").read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "records", "figures"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--run", choices=("nbse2_tip", "nbse2_tip4"), default="nbse2_tip")
    args = parser.parse_args()
    use_run(args.run)
    if args.command == "prepare":
        prepare(args.workers)
    elif args.command == "records":
        out = records()
        print(json.dumps({k: v for k, v in out.items() if k != "measured"}, indent=1))
    else:
        figures()


if __name__ == "__main__":
    main()
