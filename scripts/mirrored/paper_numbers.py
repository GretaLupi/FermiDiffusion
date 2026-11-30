#!/usr/bin/env python3
"""Every number the manuscript quotes for the square lattice (the mirrored run) that is not already in
results/paper/statistics.json or controls*.json, from the stored run records.

    python scripts/mirrored/paper_numbers.py     # -> results/square_mirrored/paper_numbers.json

round_trip   the square row of the round-trip table: median r of another test sample, of the prediction, of the
             entry matched to the target and of the true Hamiltonian, the share with r > 0.8, Spearman(MaxMetric, r),
             r by band position, the distance |dE|/W between the selected cut and the true energy in absolute
             value (the sign of E is not fixed by the QPI) with its reference, and the distance of the matched
             hoppings from those of the answer the draw gave
baselines    diffusion, U-Net and energy CNN on the same inputs, per sigma and on the degeneracy set
degeneracy   the degeneracy set: share of draws in each answer, maps with both, U-Net against the superposition

MaxMetric is against the nearer of the two valid answers throughout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "paper"), str(REPO / "src")]
from common import band_quantile, split  # noqa: E402

from fermidiffusion import square_mirrored as sm  # noqa: E402
from fermidiffusion.metrics import maxmetric  # noqa: E402

RUN = REPO / "results" / "square_mirrored"
MODEL = RUN / "dcond64"
MID, EDGE = 0.15, 0.35


def corr(a, b) -> float:
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def round_trip(test: dict) -> dict:
    record = json.loads((MODEL / "roundtrip.json").read_text())
    rt = record["test"]
    ex = sm.load(MODEL / "benchmark" / "roundtrip_examples_sigma_0.npz", ("items", "draw", "matched", "r", "maxmetric"))
    draws = sm.load(sm.draw_file(MODEL / "benchmark", 0), ("maxmetric", "partner_maxmetric"))
    items = ex["items"]
    mm_t, mm_p = draws["maxmetric"][ex["draw"]], draws["partner_maxmetric"][ex["draw"]]
    assert np.allclose(mm_t, ex["maxmetric"])
    nearer, mirror = np.maximum(mm_t, mm_p), mm_p > mm_t
    r = np.asarray(rt["sigmas"]["0.0"]["r_pred"])
    assert np.allclose(r, ex["r"], atol=1e-6)
    energy, width = test["energy"][items], test["bandwidth"][items]
    folded = np.abs(np.abs(ex["matched"][:, 2]) - np.abs(energy)) / width
    rng = np.random.default_rng(0)
    other = np.abs(np.abs(energy[rng.permutation(len(items))]) - np.abs(energy)) / width
    distance = np.abs(band_quantile("square_mirrored", test)[items] - 0.5)
    sign = np.where(mirror, -1.0, 1.0)                 # hoppings of the answer the draw gave
    hop = np.abs(ex["matched"][:, :2] - sign[:, None] * test["hoppings"][items][:, 1:])
    return {"library_size": record["library_size"], "n": int(len(items)),
            "median_r": {"other": float(np.median(rt["r_other"])), "prediction": float(np.median(r)),
                         "target": float(np.median(rt["r_target"])), "true_hamiltonian": float(np.median(rt["r_true"]))},
            "median_r_by_sigma": {s: float(np.median(v["r_pred"])) for s, v in rt["sigmas"].items()},
            "share_r_above_0p8": float(np.mean(r > 0.8)),
            "spearman_maxmetric_r": float(spearmanr(nearer, r).correlation),
            "median_r_mid_band": float(np.median(r[distance < MID])),
            "median_r_band_edges": float(np.median(r[distance > EDGE])),
            "share_draws_in_mirror_answer": float(mirror.mean()),
            "abs_energy_error_over_W": {"median": float(np.median(folded)), "share_below_0p05": float(np.mean(folded < 0.05)),
                                        "median_other_test_sample": float(np.median(other))},
            "matched_hoppings_median_distance": {"t1": float(np.median(hop[:, 0])), "t2": float(np.median(hop[:, 1]))}}


def baselines(analysis: dict) -> dict:
    keep = ("diffusion", "unet_paper", "unet_wide", "cnn_paper", "cnn_wide")
    fields = ("mm_nearer_mean", "mm_nearer_median", "dE_modulo_median")
    out = {"training": json.loads((MODEL / "baselines" / "training.json").read_text()), "sigmas": {}}
    out["training"] = {k: {kk: v[kk] for kk in ("best_epoch", "best_validation_mse", "parameters")}
                       for k, v in out["training"].items()}
    for sigma, row in sorted(analysis["sigmas"].items(), key=lambda kv: float(kv[0])):
        out["sigmas"][sigma] = {k: {f: row[k][f] for f in fields if f in row[k]} for k in keep}
    return out


def degeneracy(test: dict, analysis: dict) -> dict:
    deg = analysis["degeneracy"]
    base = sm.load(MODEL / "baselines" / "predictions.npz",
                   ("items__degeneracy", "unet_paper__degeneracy", "unet_wide__degeneracy", "energy_paper__degeneracy",
                    "energy_wide__degeneracy"))
    items = base["items__degeneracy"]
    target = sm.unit_target(test["fermi"][items])
    out = {"maps": int(len(items)), "maps_at_zero_energy": int(test["is_zero"][items].sum()),
           "draws_per_map": sm.DEGENERACY_DRAWS,
           "diffusion": {k: deg["diffusion"][k] for k in ("mm_nearer_mean", "mm_nearer_median", "share_partner_mode",
                                                          "share_maps_with_both_modes", "median_partner_fraction",
                                                          "dE_modulo_median", "validity_lib_mm_median")}}
    fraction = np.asarray(deg["diffusion"]["partner_fraction_per_map"])
    out["diffusion"]["share_maps_with_a_draw_of_each"] = float(np.mean((fraction > 0) & (fraction < 1)))
    nonzero = ~test["is_zero"][items].astype(bool)
    for noise in ("paper", "wide"):
        unet = base[f"unet_{noise}__degeneracy"].astype(np.float64)
        blend = [(t + sm.roll(t)) / 2 for t in target]
        out[f"unet_{noise}"] = {
            **{k: deg[f"unet_{noise}"][k] for k in ("mm_nearer_mean", "mm_nearer_median", "validity_lib_mm_median")},
            "median_corr_with_one_answer": float(np.median([max(corr(u, t), corr(u, sm.roll(t))) for u, t in zip(unet, target)])),
            "median_corr_with_mean_of_both": float(np.median([corr(u, b) for u, b in zip(unet, blend)])),
            "median_maxmetric_of_mean_of_both": float(np.median([maxmetric(b, t) for b, t in zip(blend, target)]))}
        e = base[f"energy_{noise}__degeneracy"].astype(np.float64)
        out[f"cnn_{noise}"] = {"max_abs_prediction": float(np.abs(e).max()),
                               "median_abs_true_energy_nonzero": float(np.median(np.abs(test["energy"][items][nonzero]))),
                               "dE_over_W_median_nonzero": float(np.median(np.abs(e[nonzero] - test["energy"][items][nonzero])
                                                                             / test["bandwidth"][items][nonzero]))}
    return out


def main() -> None:
    test = split("square_mirrored", "test")
    analysis = json.loads((MODEL / "analysis.json").read_text())
    dataset = json.loads((RUN / "dataset" / "dataset.json").read_text())
    history = json.loads((MODEL / "training_history.json").read_text())
    result = {"dataset": {"files": {k: {kk: vv for kk, vv in v.items() if kk in ("samples", "pairs")}
                                    for k, v in dataset["files"].items()}, "gates": dataset["gates"]},
              "training": {"best_epoch": history["best_epoch"], "best_validation_loss": history["best_validation_loss"],
                           "epochs": len(history["validation_loss"])},
              "round_trip": round_trip(test), "baselines": baselines(analysis), "degeneracy": degeneracy(test, analysis)}
    path = RUN / "paper_numbers.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "baselines"}, indent=1))
    print(json.dumps(result["baselines"]["training"], indent=1))
    for sigma, row in result["baselines"]["sigmas"].items():
        print(sigma, {k: {f: round(x, 3) for f, x in v.items()} for k, v in row.items()})


if __name__ == "__main__":
    main()
