#!/usr/bin/env python3
"""Every number the manuscript quotes for 1H-NbSe2 with the tip model (run nbse2_tip), from the stored run records.

    python scripts/nbse2_tip/paper_numbers.py [--run nbse2_tip]    # -> results/R/paper_numbers.json

The run has two maps per Fermi surface, at independent tip heights, so the references that compare targets (the
random-pair floor, the mean-surface baseline and the one-pixel value) skip pairs of maps that share a target and
reduce to the values of the nbse2 run when the targets are the same. ``--run nbse2`` recomputes the paper's current
NbSe2 numbers with the same code, as a check of the definitions against results/paper/statistics.json.

dataset      sizes, tip settings and the adjacent-energy correlation of the dataset record
training     selected epoch and training time
benchmark    MaxMetric per sigma (Table III), the reference values and MaxMetric by band position (Table IV)
round_trip   the NbSe2 row of Table V (plain r, and angular r with the radial profile removed for the tip run)
cut          distance between the selected cut and the true energy (cut_energy.json of the run)
flips        test maps of the band bottom read as the band top, and the training maps that cover them
measured     the measured maps: grid height, round trip against the random cuts, selected cut per bias
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "paper"), str(REPO / "src")]
from common import item_means, maxmetric, targets  # noqa: E402

from fermidiffusion.benchmark import SIGMAS, draw_file  # noqa: E402

MID, EDGE = 0.15, 0.35          # as scripts/paper/statistics.py
MEASURED = (-40.0, 380.0)       # range of the measured biases (mV)


def load(path, keys=None) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


def one_pixel(target) -> float:
    return 0.5 * (maxmetric(np.roll(target, 1, 0), target) + maxmetric(np.roll(target, 1, 1), target))


def sample_key(test: dict) -> np.ndarray:
    """One id per Fermi surface: maps with the same Hamiltonian and energy share their target."""
    keys = {}
    return np.array([keys.setdefault((int(m), round(float(e), 9)), len(keys))
                     for m, e in zip(test["model_seed"], test["energy_eV"])])


def benchmark(run: Path) -> dict:
    test = load(run / "dataset" / "test.npz", ("fermi", "model_seed", "energy_eV", "energy_quantile"))
    train = load(run / "dataset" / "train.npz", ("fermi",))
    key = sample_key(test)
    unique = np.unique(key, return_index=True)[1]
    images = targets(test["fermi"][unique])                     # one image per Fermi surface
    n = len(images)
    pairs = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                pairs[i, j] = maxmetric(images[i], images[j])
    pixel = np.array([one_pixel(t) for t in images])
    mean_surface = targets(train["fermi"]).mean(axis=0)
    items = item_means(load(draw_file(run / "dcond64" / "benchmark", 0), ("dataset_indices", "maxmetric")))
    assert len(items) == len(key)
    distance = np.abs(test["energy_quantile"] - 0.5)

    def subset(rows):
        surfaces = np.unique(key[rows])                         # floor between different Fermi surfaces
        return {"n_maps": int(len(rows)), "n_surfaces": int(len(surfaces)),
                "floor": float(np.nanmean(pairs[np.ix_(surfaces, surfaces)])),
                "model": float(items[rows].mean()), "one_pixel": float(pixel[key[rows]].mean())}

    summary = json.loads((run / "dcond64" / "benchmark" / "summary.json").read_text())
    return {"sigmas": {f"{r['sigma']:g}": {k: r[k] for k in ("mean", "median", "p05", "p95")} for r in summary["rows"]},
            "reference": {"floor": float(np.nanmean(pairs)),
                          "mean_surface": float(np.mean([maxmetric(mean_surface, t) for t in images])),
                          "one_pixel": float(pixel.mean())},
            "band_position": {"all": subset(np.arange(len(key))), "mid_band": subset(np.flatnonzero(distance < MID)),
                              "band_edges": subset(np.flatnonzero(distance > EDGE))},
            "maps_per_surface": float(len(key) / n)}


def round_trip(run: Path) -> dict:
    rt = json.loads((run / "dcond64" / "roundtrip.json").read_text())["test"]
    zero = rt["sigmas"]["0.0"]
    r, mm = np.asarray(zero["r_pred"]), np.asarray(zero["maxmetric"])
    out = {"median_r": {"other": float(np.median(rt["r_other"])), "prediction": float(np.median(r)),
                        "target": float(np.median(rt["r_target"])), "true_hamiltonian": float(np.median(rt["r_true"]))},
           "median_r_by_sigma": {s: float(np.median(v["r_pred"])) for s, v in rt["sigmas"].items()},
           "share_r_above_0p8": float(np.mean(r > 0.8)),
           "spearman_maxmetric_r": float(spearmanr(mm, r).correlation)}
    if "r_pred_angular" in zero:
        out["median_r_angular"] = {"other": float(np.median(rt["r_other_angular"])),
                                   "prediction": float(np.median(zero["r_pred_angular"])),
                                   "true_hamiltonian": float(np.median(rt["r_true_angular"]))}
    return out


def cut(run: Path) -> dict:
    record = json.loads((run / "dcond64" / "cut_energy.json").read_text()) if (run / "dcond64" / "cut_energy.json").exists() \
        else json.loads((REPO / "results" / "paper" / "cut_energy.json").read_text())
    test = record["test"][run.name]
    keep = ("n", "median_abs_error_over_W", "fraction_within_0p05_W", "chance_median_abs_error_over_W",
            "median_abs_error_over_W_by_height")
    out = {k: test[k] for k in keep if k in test}
    ex = load(run / "dcond64" / "benchmark" / "roundtrip_examples_sigma_0.npz", ("items", "matched_energy_eV"))
    data = load(run / "dataset" / "test.npz", ("energy_eV",))
    out["median_abs_error_meV"] = float(1e3 * np.median(np.abs(ex["matched_energy_eV"] - data["energy_eV"][ex["items"]])))
    return out


def flips(run: Path) -> dict | None:
    test = load(run / "dataset" / "test.npz")
    if "tip_height_A" not in test:
        return None
    ex = load(run / "dcond64" / "benchmark" / "roundtrip_examples_sigma_0.npz", ("items", "matched_energy_eV"))
    true, read = 1e3 * test["energy_eV"][ex["items"]], 1e3 * ex["matched_energy_eV"]
    up, down = (true < -100) & (read > 300), (true > 300) & (read < -100)
    q = test["energy_quantile"][ex["items"]]
    train = load(run / "dataset" / "train.npz", ("energy_quantile", "tip_height_A"))
    bottom = train["energy_quantile"] < 0.15
    rows = np.flatnonzero(up)
    return {"n_maps": int(len(true)), "bottom_read_as_top": int(up.sum()), "top_read_as_bottom": int(down.sum()),
            "true_energy_meV": [float(v) for v in true[rows]], "read_energy_meV": [float(v) for v in read[rows]],
            "band_quantile": [float(v) for v in q[rows]],
            "tip_height_A": [float(v) for v in test["tip_height_A"][ex["items"]][rows]],
            "max_band_quantile": float(q[rows].max()) if len(rows) else None,
            "inside_measured_range": int(np.sum((true[rows] >= MEASURED[0]) & (true[rows] <= MEASURED[1]))),
            "training_band_bottom_maps": int(bottom.sum()),
            "training_band_bottom_maps_below_1A": int(np.sum(bottom & (train["tip_height_A"] < 1.0)))}


def measured(run: Path) -> dict:
    rt = json.loads((run / "dcond64" / "roundtrip.json").read_text())["experiment"]
    rows = rt.get("c6sym_heights", {}).get("rows") or rt["c6sym"]
    height = rt.get("c6sym_heights", {}).get("tip_height_A")
    chance = json.loads((run / "controls" / "chance_measured.json").read_text())["rows"] \
        if (run / "controls" / "chance_measured.json").exists() else \
        json.loads((REPO / "results" / "paper" / "cut_energy.json").read_text())["chance"]["nbse2"]["rows"]
    cuts_path = run / "dcond64" / "experiment" / "c6sym" / "all_draw_cuts.json"
    cuts = json.loads(cuts_path.read_text()) if cuts_path.exists() else \
        json.loads((REPO / "results" / "paper" / "cut_energy.json").read_text())["nbse2_experiment"]["draws"]["dcond64"]
    out = []
    for row, c, d in zip(rows, chance, cuts):
        assert np.isclose(row["bias_mV"], c["bias_mV"]) and np.isclose(row["bias_mV"], d["bias_mV"])
        r, e = np.asarray(row["r"]), 1e3 * np.asarray(d["matched_energy_eV"])
        out.append({"bias_mV": round(float(row["bias_mV"])), "median_r": float(np.median(r)),
                    "r_p10": float(np.percentile(r, 10)), "r_p90": float(np.percentile(r, 90)),
                    **{f"chance_{k}": float(c[k]) for k in ("p25", "median", "p75", "max") if k in c},
                    "share_of_random_cuts_below": None,
                    "cut_median_meV": float(np.median(e)), "cut_p10_meV": float(np.percentile(e, 10)),
                    "cut_p90_meV": float(np.percentile(e, 90)), "share_draws_above_half_filling": float(np.mean(e > 0)),
                    "draws": int(len(e))})
    above = [r["bias_mV"] for r in out if r["median_r"] > r["chance_p75"]]
    below_median = [r["bias_mV"] for r in out if r["median_r"] < r["chance_median"]]
    summary = json.loads((run / "dcond64" / "experiment" / "c6sym" / "summary.json").read_text())
    return {"grid_height_A": height, "biases_above_random_cut_p75": above,
            "biases_below_random_cut_median": below_median,
            "median_training_distance_percentile": summary["median_training_distance_percentile"], "rows": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="nbse2_tip")
    args = parser.parse_args()
    run = REPO / "results" / args.run
    dataset = json.loads((run / "dataset" / "dataset.json").read_text())
    history = json.loads((run / "dcond64" / "training_history.json").read_text())
    train = run / "provenance" / "train_dcond64.json"
    result = {"run": args.run,
              "dataset": {"settings": {k: v for k, v in dataset.get("settings", {}).items()
                                       if k in ("tip_height_range_A", "barrier_eV", "maps_per_sample", "fine_grid_factor")},
                          "maps": {k: v["samples"] for k, v in dataset["files"].items()},
                          "adjacent_energy_qpi_correlation": dataset.get("adjacent_energy_qpi_correlation"),
                          "median_qpi_correlation_between_copies": dataset.get("median_qpi_correlation_between_copies")},
              "training": {"best_epoch": history["best_epoch"], "epochs": len(history["validation_loss"])},
              "benchmark": benchmark(run), "round_trip": round_trip(run), "cut": cut(run), "flips": flips(run),
              "measured": measured(run)}
    if train.exists():
        p = json.loads(train.read_text())
        result["training"]["hours"] = (p["finished"] - p["started"]) / 3600
    if args.run != "nbse2":
        (run / "paper_numbers.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "measured"}, indent=1))
    m = result["measured"]
    print(f"measured: grid z = {m['grid_height_A']} A, above p75 at {len(m['biases_above_random_cut_p75'])}/15 "
          f"{m['biases_above_random_cut_p75']}, below the random-cut median at {m['biases_below_random_cut_median']}, "
          f"training distance {m['median_training_distance_percentile']:.2f}")
    for row in m["rows"]:
        print(f"  {row['bias_mV']:4d} mV  r {row['median_r']:5.2f} [{row['r_p10']:5.2f},{row['r_p90']:5.2f}]  chance IQR "
              f"{row['chance_p25']:5.2f}..{row['chance_p75']:5.2f} med {row['chance_median']:5.2f} max {row.get('chance_max', np.nan):5.2f}"
              f"  cut {row['cut_median_meV']:6.0f} [{row['cut_p10_meV']:5.0f},{row['cut_p90_meV']:5.0f}] meV, "
              f"above 0: {row['share_draws_above_half_filling']:.2f}")


if __name__ == "__main__":
    main()
