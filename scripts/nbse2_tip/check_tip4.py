#!/usr/bin/env python3
"""Does nbse2_tip4 fix the band-bottom flips of nbse2_tip without making anything else worse?

    python scripts/nbse2_tip/check_tip4.py      # prints the checks, writes results/nbse2_tip4/dcond64/acceptance.json

The three checks agreed before the run (both tip runs share the test sets, so every number is on the same maps):

1. fixed-height test set: the band bottom (quantile < 0.15) improves at every height, and no other quantile bin
   loses more than 0.02 in mean MaxMetric at any height
2. own test set: mean MaxMetric at sigma = 0 within 0.02 of nbse2_tip or above, and fewer band-bottom flips
   (true E < -100 meV read as a cut above +300 meV) than its 12 of 240
3. measured maps: at least as many biases as nbse2_tip with the median round-trip r above the random-cut p75
   (the paper's test; chance from the 120 fixed-height test maps at the run's grid height), and the selected cut
   positive at every bias from 140 to 290 mV
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
RUNS = ("nbse2_tip", "nbse2_tip4")
BINS = ((0.0, 0.15), (0.15, 0.3), (0.3, 0.7), (0.7, 0.85), (0.85, 1.0))
HEIGHTS = (0, 2, 4, 6)
TOLERANCE = 0.02


def fixed_height() -> dict:
    fixed = np.load(RESULTS / "nbse2_tip" / "dataset" / "test_fixed_z.npz")
    folders = {"nbse2": RESULTS / "nbse2_tip" / "dcond64" / "benchmark_z_nbse2",
               **{run: RESULTS / run / "dcond64" / "benchmark_z" for run in RUNS}}
    out = {}
    for name, folder in folders.items():
        rows = {}
        for z in HEIGHTS:
            data = np.load(folder / f"maxmetric_z_{z}A.npz")
            q = fixed["energy_quantile"][data["dataset_indices"]]
            rows[str(z)] = {f"{lo:g}-{hi:g}": float(data["maxmetric"][(q >= lo) & (q < hi)].mean()) for lo, hi in BINS}
        out[name] = rows
    old, new = out["nbse2_tip"], out["nbse2_tip4"]
    bottom = f"{BINS[0][0]:g}-{BINS[0][1]:g}"
    others = [k for k in old["0"] if k != bottom]
    out["pass"] = bool(all(new[z][bottom] > old[z][bottom] for z in old)
                       and all(new[z][k] >= old[z][k] - TOLERANCE for z in old for k in others))
    return out


def own_test() -> dict:
    test = np.load(RESULTS / "nbse2_tip" / "dataset" / "test.npz")
    out = {}
    for run in RUNS:
        mm = float(np.load(RESULTS / run / "dcond64" / "benchmark" / "maxmetric_sigma_0.npz")["maxmetric"].mean())
        rt = json.loads((RESULTS / run / "dcond64" / "roundtrip.json").read_text())["test"]["sigmas"]["0.0"]
        items = np.array(rt["items"])
        true, matched = 1e3 * test["energy_eV"][items], 1e3 * np.array(rt["matched_energy_eV"])
        out[run] = {"mean_mm_sigma0": mm, "flips": int(((true < -100) & (matched > 300)).sum()), "n": len(items)}
    old, new = out["nbse2_tip"], out["nbse2_tip4"]
    out["pass"] = bool(new["mean_mm_sigma0"] >= old["mean_mm_sigma0"] - TOLERANCE and new["flips"] < old["flips"])
    return out


def measured() -> dict:
    from fermidiffusion.nbse2.roundtrip import corr

    with np.load(RESULTS / "nbse2_tip" / "experiment" / "inputs.npz") as data:
        maps, bias = data["c6sym"], data["bias_mV"]
    fixed = np.load(RESULTS / "nbse2_tip" / "dataset" / "test_fixed_z.npz")
    out = {}
    for run in RUNS:
        heights = json.loads((RESULTS / run / "dcond64" / "roundtrip.json").read_text())["experiment"]["c6sym_heights"]
        z = heights["tip_height_A"]
        pool = fixed["qpi"][np.isclose(fixed["tip_height_A"], z)] if np.isclose(fixed["tip_height_A"], z).any() else None
        if pool is None:        # a grid height without fixed-height maps: the nearest one
            nearest = min(HEIGHTS, key=lambda h: abs(h - z))
            pool = fixed["qpi"][np.isclose(fixed["tip_height_A"], nearest)]
        cuts = json.loads((RESULTS / run / "dcond64" / "experiment" / "c6sym" / "all_draw_cuts.json").read_text())
        rows = []
        for i, row in enumerate(heights["rows"]):
            chance = np.array([corr(maps[i], q) for q in pool])
            cut = 1e3 * np.median(cuts[i]["matched_energy_eV"])
            rows.append({"bias_mV": float(bias[i]), "median_r": float(np.median(row["r"])),
                         "chance_p75": float(np.percentile(chance, 75)), "chance_p95": float(np.percentile(chance, 95)),
                         "cut_meV": float(cut)})
        passing = [r["bias_mV"] for r in rows if r["median_r"] > r["chance_p75"]]
        out[run] = {"grid_height_A": z, "biases_above_p75": passing, "rows": rows,
                    "cuts_positive_140_290": all(r["cut_meV"] > 0 for r in rows if 140 <= round(r["bias_mV"]) <= 290)}
    out["pass"] = bool(len(out["nbse2_tip4"]["biases_above_p75"]) >= len(out["nbse2_tip"]["biases_above_p75"])
                       and out["nbse2_tip4"]["cuts_positive_140_290"])
    return out


def main() -> None:
    import sys
    sys.path.insert(0, str(REPO / "src"))
    result = {"fixed_height": fixed_height(), "own_test": own_test(), "measured": measured()}
    result["all_pass"] = all(result[k]["pass"] for k in ("fixed_height", "own_test", "measured"))
    (RESULTS / "nbse2_tip4" / "dcond64" / "acceptance.json").write_text(json.dumps(result, indent=1) + "\n")

    fh = result["fixed_height"]
    print("1. fixed-height test set, mean MaxMetric by band quantile (current / tip / tip4)")
    for lo, hi in BINS:
        key = f"{lo:g}-{hi:g}"
        print(f"   q {key:>9}: " + " | ".join(f"z={z}: {fh['nbse2'][str(z)][key]:.2f} / {fh['nbse2_tip'][str(z)][key]:.2f} / "
                                               f"{fh['nbse2_tip4'][str(z)][key]:.2f}" for z in HEIGHTS))
    print(f"   pass: {fh['pass']}")
    ot = result["own_test"]
    print(f"2. own test set: MM {ot['nbse2_tip']['mean_mm_sigma0']:.3f} -> {ot['nbse2_tip4']['mean_mm_sigma0']:.3f}, "
          f"flips {ot['nbse2_tip']['flips']} -> {ot['nbse2_tip4']['flips']} of {ot['nbse2_tip4']['n']}; pass: {ot['pass']}")
    ms = result["measured"]
    for run in RUNS:
        print(f"3. {run}: grid z = {ms[run]['grid_height_A']:g} A, {len(ms[run]['biases_above_p75'])}/15 above the "
              f"random-cut p75 {ms[run]['biases_above_p75']}, cuts 140-290 mV positive: {ms[run]['cuts_positive_140_290']}")
    print(f"   pass: {ms['pass']}\nall pass: {result['all_pass']}")


if __name__ == "__main__":
    main()
