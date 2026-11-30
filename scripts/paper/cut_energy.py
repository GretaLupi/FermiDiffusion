"""Energy of the cut: which energy of the band does the model select for a QPI map?

In the round trip (``<system>/roundtrip.py``) a prediction is matched to a library entry, a
Hamiltonian at one energy. That energy is the cut of the band the model selected, and for a
measured map at bias V it gives the shift of the chemical potential, E = eV + delta.

test    The simulated 1T-TaSe2 test set, sigma = 0, one draw per test sample: the matched energy stored
        in dcond64/benchmark/roundtrip_examples_sigma_0.npz against the true energy of the sample,
        in units of the bandwidth W of the sample's Hamiltonian. Reference: the true energy of
        another test sample. Stored records only. (The square lattice and NbSe2 have their own
        cut_energy.json, from scripts/mirrored and scripts/nbse2_tip.)
nbse2   Measured 1H-NbSe2 grid without the diffusion model: each measured input correlated with the
        QPI of the unperturbed band, simulated without the tip on a grid of energies and CDW
        amplitudes. CPU, a few minutes on 12 cores.
contour How far the contour of the unperturbed NbSe2 band moves on the target image across 60 mV
        (seconds).
tase2   Measured 1T-TaSe2 grid, from roundtrip.json and the stored round-trip examples: the
        matched energy against bias, and the agreement between measured and re-simulated QPI
        split into the radial profile and what is left after subtracting it. With the raw grid
        (not in git; --grid PATH if it is not in data/), also the dI/dV spectrum averaged over
        the cropped region, its two peaks and the gap between them, and the round trip there.

chance  The measured 1T-TaSe2 grid: the round trip's r between each measured input and the QPI of
        every sample of the dataset, taken blindly. This is what an arbitrary cut scores, and the
        reference the round-trip r of the measured maps is read against. The same for the
        simulated test set (each test QPI against every other map of its dataset), which is the
        reference band of the benchmark figure. Stored records only. (NbSe2:
        results/nbse2_tip/controls/chance_measured.json and the run's cut_energy.json.)

    python scripts/paper/cut_energy.py test | nbse2 [--workers N] | contour | tase2 [--grid PATH] | chance
        -> results/paper/cut_energy.json, one key per command
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import OUTPUT, RUNS, split
from fermidiffusion.metrics import maxmetric
from fermidiffusion.square_lattice import dispersion

RECORD = OUTPUT / "cut_energy.json"
CHANCE_PERMUTATIONS = 200
WINDOW_MV = (20.0, 80.0)                                # NbSe2 biases where the round trip works
SCAN_ENERGIES = np.round(np.arange(-0.20, 0.3001, 0.01), 3)   # eV from half filling
SCAN_CDW = (0.0, 0.05, 0.10, 0.15, 0.20)                # eV peak to peak, the range of the ensemble
SCAN_TOLERANCE = 0.03                                   # r this close to the best counts as equally good
GOOD_R = 0.4                                            # 1T-TaSe2 maps whose round trip looks good
ENERGY_GROUPS = 8                                       # test samples per system: 120, so 15 per group
GAP_FACTOR = 2.0                                        # gap: dI/dV below this times its zero-bias value
PEAK_HALF_WIDTH_MV = 50.0                               # inputs this close to a dI/dV peak count as on it


def update_record(key: str, value: dict) -> None:
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record[key] = value
    RECORD.write_text(json.dumps(record, indent=1) + "\n")


# ---------------------------------------------------------------------------------- test sets
def test_errors(system: str) -> dict:
    """|E_matched - E_true| / W for the sigma = 0 draw of each test sample."""
    test = split(system, "test")
    with np.load(RUNS[system] / "dcond64" / "benchmark" / "roundtrip_examples_sigma_0.npz") as data:
        ex = {key: data[key] for key in data.files if key.startswith("matched") or key == "items"}
    items = ex["items"]
    if system == "square":
        matched, true, width = ex["matched"][:, 2], test["energy"][items], test["bandwidth"][items]
        unit = "t"
    elif system == "nbse2":
        matched, true, width = ex["matched_energy_eV"], test["energy_eV"][items], test["bandwidth_eV"][items]
        unit = "eV"
    else:
        matched, true = ex["matched_energy_meV"], test["energy_meV"][items]
        width, unit = (test["band_max_meV"] - test["band_min_meV"])[items], "meV"
    error = np.abs(matched - true) / width
    rng = np.random.default_rng(0)
    chance = np.concatenate([np.abs(true[rng.permutation(len(true))] - true) / width
                             for _ in range(CHANCE_PERMUTATIONS)])
    out = {"n": len(items), "energy_unit": unit,
           "median_abs_error_over_W": float(np.median(error)),
           "p90_abs_error_over_W": float(np.percentile(error, 90)),
           "fraction_within_0p05_W": float(np.mean(error < 0.05)),
           "median_abs_error": float(np.median(np.abs(matched - true))),
           "median_bandwidth": float(np.median(width)),
           "pearson_matched_true": float(np.corrcoef(matched, true)[0, 1]),
           "chance_median_abs_error_over_W": float(np.median(chance)),
           "items": [int(i) for i in items], "abs_error_over_W": [float(v) for v in error]}
    if system == "square":   # here the matched entry is also another Hamiltonian
        hoppings = test["hoppings"][items]
        out["median_abs_error_t1"] = float(np.median(np.abs(ex["matched"][:, 0] - hoppings[:, 1])))
        out["median_abs_error_t2"] = float(np.median(np.abs(ex["matched"][:, 1] - hoppings[:, 2])))
        steps = []
        for h in hoppings[::4]:   # four energies per Hamiltonian
            eps = dispersion(h, 256)
            steps.append(np.diff(np.quantile(eps, [0.02, 0.98]))[0] / 39 / (eps.max() - eps.min()))
        out["library_energy_step_over_W"] = float(np.median(steps))
    return out


def test_sets() -> dict:
    out = {system: test_errors(system) for system in ("tase2_chiral",)}
    update_record("test", out)
    return {system: {k: v for k, v in r.items() if not isinstance(v, list)} for system, r in out.items()}


# --------------------------------------------------------------------- measured 1H-NbSe2 grid
def _scan_qpi(job) -> np.ndarray:
    from fermidiffusion.nbse2 import dataset as ds
    from fermidiffusion.nbse2.model import base_model
    cdw, energy, seed = job
    model = base_model(cdw)
    return ds.simulate(model, energy, np.mean(ds.ETA_FERMI_FRACTION) * model.bandwidth, seed)["qpi"]


def quantiles(values) -> list[float]:
    return [float(v) for v in np.percentile(values, (10, 25, 50, 75, 90))]


def nbse2_experiment(workers: int) -> dict:
    """What the measured NbSe2 maps say without the diffusion model: each measured input correlated with
    the QPI of the reference band simulated without the tip on a grid of energies and CDW amplitudes.
    The cut that the model selects for every draw is in results/nbse2_tip/dcond64/experiment/c6sym/
    all_draw_cuts.json (scripts/nbse2_tip/compare.py records)."""
    from fermidiffusion.nbse2 import roundtrip as rt

    run = RUNS["nbse2"]
    out = {"window_mV": list(WINDOW_MV)}
    with np.load(run / "experiment" / "inputs.npz") as data:
        bias, inputs = data["bias_mV"], data["c6sym"]
    jobs = [(c, float(e), 5000 + 100 * k + i) for k, c in enumerate(SCAN_CDW) for i, e in enumerate(SCAN_ENERGIES)]
    with ProcessPoolExecutor(workers) as executor:
        simulated = np.array(list(executor.map(_scan_qpi, jobs, chunksize=2)))
    simulated = simulated.reshape(len(SCAN_CDW), len(SCAN_ENERGIES), *simulated.shape[1:])
    r = np.array([[[rt.corr(m, q) for q in row] for row in simulated] for m in inputs])    # (bias, cdw, energy)
    scan = []
    for i, b in enumerate(bias):
        c, e = np.unravel_index(int(np.argmax(r[i])), r[i].shape)
        close = np.flatnonzero(r[i].max(axis=0) > r[i].max() - SCAN_TOLERANCE)
        scan.append({"bias_mV": float(b), "best_r": float(r[i, c, e]), "best_energy_eV": float(SCAN_ENERGIES[e]),
                     "best_cdw_eV": float(SCAN_CDW[c]),
                     "energies_within_tolerance_eV": [float(SCAN_ENERGIES[k]) for k in close],
                     "r_best_cdw_by_energy": [float(v) for v in r[i].max(axis=0)]})
    out["direct_scan"] = {"energies_eV": [float(e) for e in SCAN_ENERGIES], "cdw_eV": list(SCAN_CDW),
                          "tolerance": SCAN_TOLERANCE, "rows": scan}
    update_record("nbse2_experiment", out)
    return {"direct_scan": {f"{row['bias_mV']:.0f} mV": (round(1e3 * row["best_energy_eV"]), round(row["best_r"], 2),
                                                         round(1e3 * min(row["energies_within_tolerance_eV"])),
                                                         round(1e3 * max(row["energies_within_tolerance_eV"])))
                            for row in scan if WINDOW_MV[0] - 1 < row["bias_mV"] < WINDOW_MV[1] + 1}}


def nbse2_contour_shift() -> dict:
    """How far the contour of the unperturbed band (CDW 100 meV) moves on the 64 x 64 target
    image across the width of the working window: the mean distance d_sym = 1/MM - 1 (pixels)
    between the targets at E and E + window, for E where the model places the measured maps."""
    from fermidiffusion.nbse2 import dataset as ds, roundtrip as rt
    from fermidiffusion.nbse2.model import G_BRAGG, base_model

    model = base_model(0.1)
    eta = np.mean(ds.ETA_FERMI_FRACTION) * model.bandwidth
    width = 1e-3 * (WINDOW_MV[1] - WINDOW_MV[0])

    def image(energy):
        return rt.target(ds.fermi_canvas(model, energy, eta, ds.FERMI_EXTENT * G_BRAGG, ds.IMAGE_SIZE,
                                         ds.ORIENTATION_DEG))

    starts = (0.09, 0.10, 0.12)
    out = {"cdw_eV": 0.1, "window_eV": width, "window_over_W": width / model.bandwidth, "start_energy_eV": list(starts),
           "mean_contour_distance_px": [float(1.0 / maxmetric(image(e), image(e + width)) - 1.0) for e in starts]}
    update_record("nbse2_contour_shift", out)
    return out


# --------------------------------------------------------------------- measured 1T-TaSe2 grid
def radial_angular(a: np.ndarray, b: np.ndarray, inner: float) -> tuple[float, float]:
    """Pearson r between the radial profiles of two maps (means over rings one pixel wide,
    from ``inner`` to the edge of the inscribed disc, radii in half-widths of the frame), and
    between what is left of each map on those pixels after subtracting its profile."""
    n = a.shape[0]
    axis = np.linspace(-1.0, 1.0, n)
    radius = np.hypot(*np.meshgrid(axis, axis, indexing="ij"))
    keep = (radius >= inner) & (radius <= 1.0)
    ring = np.floor((radius[keep] - inner) / (2.0 / (n - 1))).astype(int)
    count = np.bincount(ring)
    profiles = [np.bincount(ring, image[keep]) / count for image in (a, b)]
    rest = [image[keep] - profile[ring] for image, profile in zip((a, b), profiles)]
    return float(np.corrcoef(*profiles)[0, 1]), float(np.corrcoef(*rest)[0, 1])


def tase2_spectrum(grid_path: Path | None) -> dict | None:
    """dI/dV averaged over the cropped region (defects down-weighted), in the units of the file,
    with the largest peak on each side of zero bias and the gap around zero bias."""
    from fermidiffusion.grids import GRIDS, Grid

    settings = dict(GRIDS["1ttase2_monolayer"])
    if grid_path is not None:
        settings["path"] = Path(grid_path)
    if not Path(settings["path"]).exists():
        return None
    grid = Grid(**settings)
    order = np.argsort(grid.bias)
    bias = 1e3 * grid.bias[order]
    weight = grid.weight
    didv = ((grid.didv * weight[..., None]).sum(axis=(0, 1)) / weight.sum())[order]
    zero = float(np.mean(didv[np.abs(bias) < 30.0]))
    inside = np.flatnonzero((didv < GAP_FACTOR * zero) & (np.abs(bias) < 400.0))
    start = stop = int(np.argmin(np.abs(bias)))
    while start - 1 in inside:
        start -= 1
    while stop + 1 in inside:
        stop += 1
    negative, positive = bias < bias[start], (bias > bias[stop]) & (bias < 400.0)
    return {"bias_mV": [float(v) for v in bias], "didv": [float(v) for v in didv],
            "gap_mV": [float(bias[start]), float(bias[stop])], "gap_factor": GAP_FACTOR,
            "lower_peak_mV": float(bias[negative][np.argmax(didv[negative])]),
            "upper_peak_mV": float(bias[positive][np.argmax(didv[positive])])}


def tase2_experiment(grid_path: Path | None = None) -> dict:
    from fermidiffusion.tase2.grid_inputs import CENTRE_FILL

    run = RUNS["tase2_chiral"]
    rows = json.loads((run / "dcond64" / "roundtrip.json").read_text())["experiment"]["c6sym"]
    with np.load(run / "dcond64" / "experiment" / "c6sym" / "roundtrip_examples.npz") as data:
        measured, simulated = data["measured_qpi"].astype(float), data["simulated_qpi"].astype(float)
    with np.load(run / "dataset" / "train.npz") as data:
        width = float(np.median(data["band_max_meV"] - data["band_min_meV"]))
    parts = np.array([radial_angular(m, s, CENTRE_FILL) for m, s in zip(measured, simulated)])
    median_r = np.array([np.median(row["r"]) for row in rows])
    energy = np.array([row["matched_energy_meV"] for row in rows])
    good = median_r > GOOD_R
    out = {"good_r": GOOD_R, "n_inputs": len(rows), "n_good": int(good.sum()),
           "median_r_all_inputs": float(np.median(median_r)),
           "bias_range_good_mV": [float(min(r["bias_mV"] for r, g in zip(rows, good) if g)),
                                  float(max(r["bias_mV"] for r, g in zip(rows, good) if g))],
           "matched_energy_meV_range_good": [float(energy[good].min()), float(energy[good].max())],
           "matched_energy_range_good_over_W": float((energy[good].max() - energy[good].min()) / width),
           "median_bandwidth_meV": width,
           "radial_r_median_good": float(np.median(parts[good, 0])),
           "angular_r_median_good": float(np.median(parts[good, 1])),
           "rows": [{"bias_mV": float(row["bias_mV"]), "median_r": float(m), "radial_r": float(p[0]),
                     "angular_r": float(p[1]), "matched_energy_meV_median": float(np.median(e))}
                    for row, m, p, e in zip(rows, median_r, parts, energy)]}
    spectrum = tase2_spectrum(grid_path)
    if spectrum is None and RECORD.exists():   # no raw grid here: keep the stored spectrum
        spectrum = json.loads(RECORD.read_text()).get("tase2_experiment", {}).get("spectrum")
    if spectrum is not None:
        bias = np.array([row["bias_mV"] for row in rows])
        low, high = spectrum["gap_mV"]
        groups = {"gap": (bias > low) & (bias < high),
                  "lower_peak": np.abs(bias - spectrum["lower_peak_mV"]) < PEAK_HALF_WIDTH_MV,
                  "upper_peak": np.abs(bias - spectrum["upper_peak_mV"]) < PEAK_HALF_WIDTH_MV}
        out["spectrum"] = spectrum
        out["by_spectral_region"] = {
            name: {"bias_mV": [float(v) for v in bias[m]], "median_r": [float(v) for v in median_r[m]],
                   "matched_energy_meV_median": [float(v) for v in np.median(energy[m], axis=1)]}
            for name, m in groups.items()}
    update_record("tase2_experiment", out)
    return {k: v for k, v in out.items() if k not in ("rows", "spectrum")} | (
        {"gap_mV": spectrum["gap_mV"], "lower_peak_mV": spectrum["lower_peak_mV"],
         "upper_peak_mV": spectrum["upper_peak_mV"]} if spectrum else {})


# ------------------------------------------------------------- chance level of the round trip
def chance_reference() -> dict:
    """What an arbitrary cut scores on the measured maps: the round trip's Pearson r between each
    measured input and the QPI of every sample of the dataset (train, validation and test, 720),
    taken blindly, with no model involved. ``share_below_round_trip`` is the fraction of these
    samples that the round trip (median r of the ten draws in roundtrip.json) beats.
    ``swapped_input_r[i][j]`` is r between measured input i and the QPI re-simulated from the
    prediction made for input j (the median-r draws of roundtrip_examples.npz): the measured-data
    version of the shuffled-QPI control, showing that the prediction follows the map it was given."""
    from fermidiffusion.tase2.roundtrip import corr as tase2_corr

    out = {}
    for system, corr in (("tase2_chiral", tase2_corr),):
        run = RUNS[system]
        pool = np.concatenate([split(system, name)["qpi"] for name in ("train", "validation", "test")]).astype(float)
        with np.load(run / "experiment" / "inputs.npz") as data:
            bias, inputs = data["bias_mV"], data["c6sym"].astype(float)
        stored = json.loads((run / "dcond64" / "roundtrip.json").read_text())["experiment"]["c6sym"]
        assert np.allclose([row["bias_mV"] for row in stored], bias)
        rows = []
        for b, measured, row in zip(bias, inputs, stored):
            r = np.array([corr(measured, q) for q in pool])
            round_trip = float(np.median(row["r"]))
            p5, p25, p50, p75, p95 = (float(v) for v in np.percentile(r, (5, 25, 50, 75, 95)))
            rows.append({"bias_mV": float(b), "round_trip_median_r": round_trip, "p5": p5, "p25": p25, "median": p50, "p75": p75, "p95": p95,
                         "max": float(r.max()), "share_above_0p2": float(np.mean(r > 0.2)),
                         "share_below_round_trip": float(np.mean(r < round_trip))})
        # swapped inputs: measured map i against the QPI re-simulated from the prediction made for input j
        with np.load(run / "dcond64" / "experiment" / "c6sym" / "roundtrip_examples.npz") as data:
            measured, simulated, own = data["measured_qpi"].astype(float), data["simulated_qpi"].astype(float), data["r"]
            assert np.allclose(data["bias_mV"], bias)
        swapped = np.array([[corr(m, q) for q in simulated] for m in measured])
        assert np.allclose(np.diag(swapped), own, atol=1e-5)
        out[system] = {"n_samples": len(pool), "n_inputs": len(rows),
                       "n_round_trip_above_p95": int(sum(row["round_trip_median_r"] > row["p95"] for row in rows)),
                       "rows": rows, "swapped_input_r": [[float(v) for v in row] for row in swapped]}
    update_record("chance", out)
    return {**{system: {k: v for k, v in result.items() if k != "rows"} for system, result in out.items()},
            "tase2_median_over_inputs": {key: float(np.median([row[key] for row in out["tase2_chiral"]["rows"]]))
                                         for key in ("median", "p95", "max")}}


def random_cut_test_sets() -> dict:
    """What a cut chosen at random scores on the simulated test sets: the round trip's Pearson r between
    each test QPI and every other map of its dataset (train, validation and test), over the pixels the
    round trip uses. The reference band of the r panels of the benchmark figures (Figs. 3-5), defined as
    the random-cut band of the measured maps: over all test samples, and in ENERGY_GROUPS groups of equal
    size along the true energy of the cut (``by_energy``)."""
    from fermidiffusion.nbse2.experiment import masks

    band = masks()[1]
    out = {}
    for system in ("tase2_chiral",):
        def unit(maps):
            flat = (maps[:, band] if system == "nbse2" else maps.reshape(len(maps), -1)).astype(float)
            flat = flat - flat.mean(axis=1, keepdims=True)
            return flat / np.linalg.norm(flat, axis=1, keepdims=True)

        test = unit(split(system, "test")["qpi"])
        pool = unit(np.concatenate([split(system, name)["qpi"] for name in ("train", "validation", "test")]))
        r = test @ pool.T
        own = np.arange(len(test)) + len(pool) - len(test)        # the test samples close the pool
        assert np.allclose(r[np.arange(len(test)), own], 1.0)
        others = np.ones(r.shape, dtype=bool)
        others[np.arange(len(test)), own] = False
        p5, p25, p50, p75, p95 = (float(v) for v in np.percentile(r[others], (5, 25, 50, 75, 95)))
        out[system] = {"n_test": len(test), "n_pool": len(pool), "p5": p5, "p25": p25, "median": p50, "p75": p75,
                       "p95": p95}

        # the same against the energy of the cut: groups of equal size along the true energy of the test samples
        data = split(system, "test")
        energy, unit = ((data["energy"], "t") if system == "square" else
                        (1e3 * data["energy_eV"], "meV") if system == "nbse2" else (data["energy_meV"], "meV"))
        groups = np.array_split(np.argsort(energy), ENERGY_GROUPS)
        quartiles = np.array([np.percentile(r[g][others[g]], (25, 50, 75)) for g in groups])
        edges = [float(energy.min())] + [float((energy[a[-1]] + energy[b[0]]) / 2) for a, b in zip(groups[:-1], groups[1:])] \
            + [float(energy.max())]
        out[system]["by_energy"] = {"unit": unit, "edges": edges, "samples_per_group": [int(len(g)) for g in groups],
                                    "energy": [float(np.median(energy[g])) for g in groups],
                                    "p25": [float(v) for v in quartiles[:, 0]], "median": [float(v) for v in quartiles[:, 1]],
                                    "p75": [float(v) for v in quartiles[:, 2]]}
    update_record("random_cut_test", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("test", "nbse2", "contour", "tase2", "chance"))
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--grid", type=Path, help="raw 1T-TaSe2 grid, if it is not in data/")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {"test": test_sets, "tase2": lambda: tase2_experiment(args.grid), "contour": nbse2_contour_shift,
              "chance": lambda: {**chance_reference(), "test_sets": random_cut_test_sets()},
              "nbse2": lambda: nbse2_experiment(args.workers)}[args.command]()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
