"""Energy resolution test for 1T-TaSe2: the chiral model, trained at eta = 1 meV, on test maps simulated with a
larger LDOS broadening eta.

The impurity-induced Green's function G0 T G0 is retarded, so evaluating it at E + i eta is the same as
convolving the eta -> 0 LDOS with a Lorentzian of half width eta in energy: eta is the energy resolution of the
simulated map. The 120 test samples are simulated again for every eta in ETAS with the same Hamiltonians,
energies, enantiomers and impurity configurations (eta = 1 meV gives back the stored test set up to float
rounding, and the stored maps are used there).
The target Fermi surface is unchanged, since a coarser measurement does not change the Fermi surface.

Readouts for every eta:
- model: MaxMetric of the benchmark draws (sigma = 0, 300 draws cycling over the 120 maps, the noise of the
  draws the same at every eta), and the energy of the library entry matched to the first draw of each map,
  |E_matched - E_true| / W as in the round trip
- round trip: the matched entry simulated at the same eta with new impurities, r with the input; references
  r_true (true Hamiltonian, new impurities, same eta) and r_other (mean r with the other test maps)
- oracle, without the network: the true Hamiltonian in its true enantiomer simulated at ORACLE_QUANTILES with
  new impurities at the same eta, and the cut read as the quantile whose map correlates best with the input.
  This is the best possible readout for a known band: where it fails the map no longer holds the energy.
- adjacent-energy correlation of the test maps (the dataset gate, below 0.4 at eta = 1 meV)

    python -m fermidiffusion.tase2.broadening inputs --out-dir DIR [--workers N]      # CPU, ~20 min on 8 cores
    python -m fermidiffusion.tase2.broadening sample --out-dir DIR --weights W --index I --config C   # GPU
    python -m fermidiffusion.tase2.broadening analyse --out-dir DIR [--workers N]     # CPU

eta = 1 meV is not sampled again: its inputs equal the stored test set, so its draws are those of the stored
benchmark (results/tase2_chiral/dcond64/benchmark/maxmetric_sigma_0.npz).
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..metrics import adjacent_energy_correlation
from . import dataset as ds
from . import roundtrip as rt
from .model import band_energy_quantile
from .tmatrix import impurity_ldos, qpi_canvas, qpi_lattice

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "results" / "tase2_chiral"
ETAS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0)     # meV
ORACLE_QUANTILES = rt.LIBRARY_ENERGIES
SEED_ORACLE, SEED_PRED, SEED_TRUE = 500_000, 700_000, 900_000


def tag(eta: float) -> str:
    return f"{eta:g}".replace(".", "p")


def test_file(out_dir, eta: float) -> Path:
    return Path(out_dir) / "inputs" / f"test_eta_{tag(eta)}.npz"


def draws_dir(out_dir, eta: float) -> Path:
    if eta == ETAS[0]:
        return RUN / "dcond64" / "benchmark"
    return Path(out_dir) / "draws" / f"eta_{tag(eta)}"


def simulate(job) -> tuple:
    """Disorder-averaged QPI of (model seed, energy, sample seed) at eta in both enantiomers, as ds.simulate."""
    model_seed, energy, sample_seed, eta = job
    t = rt.hoppings("chiral", model_seed)
    maps = {False: np.zeros((64, 64)), True: np.zeros((64, 64))}
    first = None
    for k in range(ds.N_REALISATIONS):
        ldos, delta = impurity_ldos(ds.LATTICE_SIZE, energy, eta, ds.draw_impurities([sample_seed, k]), t)
        lattice = qpi_lattice(delta)
        for mirror in maps:
            maps[mirror] += qpi_canvas(lattice, mirror)
        first = (ldos, delta) if first is None else first
    return ({m: (q / ds.N_REALISATIONS).astype(np.float32) for m, q in maps.items()},
            first[0].astype(np.float32), first[1].astype(np.float32))


def load_test() -> dict:
    with np.load(RUN / "dataset" / "test.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r between every row of a (n, ...) and every row of b (m, ...)."""
    a = a.reshape(len(a), -1).astype(np.float64)
    b = b.reshape(len(b), -1).astype(np.float64)
    a = (a - a.mean(1, keepdims=True)) / np.linalg.norm(a - a.mean(1, keepdims=True), axis=1, keepdims=True)
    b = (b - b.mean(1, keepdims=True)) / np.linalg.norm(b - b.mean(1, keepdims=True), axis=1, keepdims=True)
    return a @ b.T


def inputs(out_dir, workers: int) -> dict:
    """Test maps at every eta (first, so the GPU stage can start), then the oracle curves r(test map, true
    Hamiltonian at each quantile)."""
    out_dir = Path(out_dir)
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    test = load_test()
    n = len(test["qpi"])
    seeds = sorted(set(int(s) for s in test["model_seed"]))
    oracle_energies = {s: [band_energy_quantile(rt.hoppings("chiral", s), q)[0] for q in ORACLE_QUANTILES]
                       for s in seeds}
    report = {"etas_meV": list(ETAS), "oracle_quantiles": [float(q) for q in ORACLE_QUANTILES], "rows": []}
    curves = np.zeros((len(ETAS), n, len(ORACLE_QUANTILES)), dtype=np.float32)
    with ProcessPoolExecutor(workers) as pool:
        for e, eta in enumerate(ETAS):
            jobs = [(int(test["model_seed"][i]), float(test["energy_meV"][i]), int(test["sample_seed"][i]), eta)
                    for i in range(n)]
            results = list(pool.map(simulate, jobs, chunksize=2))
            qpi = np.stack([r[0][bool(test["mirror"][i])] for i, r in enumerate(results)])
            if eta == ETAS[0]:      # equal up to float rounding between machines (~1e-8); keep the stored maps
                if not np.allclose(qpi, test["qpi"], rtol=1e-5, atol=1e-6 * float(test["qpi"].max())):
                    raise SystemExit("eta = 1 meV does not reproduce the stored test set")
                qpi = test["qpi"]
            arrays = dict(test, qpi=qpi, ldos=np.stack([r[1] for r in results]),
                          delta_ldos=np.stack([r[2] for r in results]),
                          eta_ldos_meV=np.full(n, eta, dtype=np.float32))
            np.savez_compressed(test_file(out_dir, eta), **arrays)
            print(f"eta {eta:g} meV: test maps written", flush=True)

        for e, eta in enumerate(ETAS):
            with np.load(test_file(out_dir, eta), allow_pickle=False) as data:
                qpi = data["qpi"]
            jobs = [(s, float(energy), SEED_ORACLE + 10_000 * e + 100 * h + k, eta)
                    for h, s in enumerate(seeds) for k, energy in enumerate(oracle_energies[s])]
            oracle = list(pool.map(simulate, jobs, chunksize=4))
            for i in range(n):
                h, mirror = seeds.index(int(test["model_seed"][i])), bool(test["mirror"][i])
                library = np.stack([oracle[h * len(ORACLE_QUANTILES) + k][0][mirror]
                                    for k in range(len(ORACLE_QUANTILES))])
                curves[e, i] = corr_rows(qpi[i:i + 1], library)[0]
            report["rows"].append({"eta_meV": eta, "adjacent_energy_qpi_correlation":
                                   float(adjacent_energy_correlation(qpi, test["model_seed"], test["energy_meV"]))})
            print(f"eta {eta:g} meV: inputs and oracle done, adjacent r "
                  f"{report['rows'][-1]['adjacent_energy_qpi_correlation']:.3f}", flush=True)
    oracle_energy = np.array([oracle_energies[int(s)] for s in test["model_seed"]])     # (n, quantiles)
    np.savez_compressed(out_dir / "oracle.npz", curves=curves, energies_meV=oracle_energy, etas_meV=np.array(ETAS))
    (out_dir / "inputs.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def sample(out_dir, weights, index: int, config) -> Path:
    from ..benchmark import sample as benchmark_sample
    from ..model import load_config

    eta = ETAS[index]
    if eta == ETAS[0]:
        raise SystemExit("eta = 1 meV uses the stored benchmark draws")
    return benchmark_sample(load_config(config), weights, test_file(out_dir, eta), 0, draws_dir(out_dir, eta))


def analyse(out_dir, workers: int) -> dict:
    out_dir = Path(out_dir)
    test = load_test()
    width = test["band_max_meV"] - test["band_min_meV"]
    true = test["energy_meV"].astype(np.float64)
    oracle = np.load(out_dir / "oracle.npz")
    rng = np.random.default_rng(0)
    chance = np.concatenate([np.abs(true[rng.permutation(len(true))] - true) / width for _ in range(20)])
    out = {"etas_meV": list(ETAS), "chance_median_abs_error_over_W": float(np.median(chance)),
           "median_bandwidth_meV": float(np.median(width)), "rows": []}
    with ProcessPoolExecutor(workers) as pool:
        library = rt.Library("chiral", pool)
        for e, eta in enumerate(ETAS):
            with np.load(test_file(out_dir, eta), allow_pickle=False) as data:
                qpi = data["qpi"]
            with np.load(draws_dir(out_dir, eta) / "maxmetric_sigma_0.npz", allow_pickle=False) as data:
                predictions, items, mm = data["predictions"], data["dataset_indices"], data["maxmetric"]
                if not np.allclose(data["qpis"][0], 2 * (qpi[items[0]] - qpi[items[0]].min())
                                   / (qpi[items[0]].max() - qpi[items[0]].min()) - 1, atol=1e-5):
                    raise SystemExit(f"eta {eta:g}: the draws were not made from these inputs")
            first = {}
            for k, i in enumerate(items):
                first.setdefault(int(i), k)
            order = sorted(first)
            matches = [library.match(predictions[first[i]]) for i in order]
            entries = [library.entries[m] for m, _ in matches]
            matched_energy = np.array([entry[2] for entry in entries])
            error = np.abs(matched_energy - true[order]) / width[order]
            jobs_pred = [(int(entry[1]), float(entry[2]), SEED_PRED + 1000 * e + i, eta)
                         for i, entry in zip(order, entries)]
            jobs_true = [(int(test["model_seed"][i]), float(true[i]), SEED_TRUE + 1000 * e + i, eta) for i in order]
            q_pred = [r[0][bool(entry[3])] for r, entry in zip(pool.map(simulate, jobs_pred, chunksize=2), entries)]
            q_true = [r[0][bool(test["mirror"][i])] for r, i in zip(pool.map(simulate, jobs_true, chunksize=2), order)]
            r_pred = [rt.corr(q, qpi[i]) for q, i in zip(q_pred, order)]
            r_true = [rt.corr(q, qpi[i]) for q, i in zip(q_true, order)]
            other = corr_rows(qpi, qpi)
            r_other = [(other[i].sum() - other[i, i]) / (len(qpi) - 1) for i in order]
            best = oracle["curves"][e].argmax(axis=1)
            oracle_energy = oracle["energies_meV"][np.arange(len(true)), best]
            oracle_error = np.abs(oracle_energy - true) / width
            contrast = oracle["curves"][e].max(axis=1) - oracle["curves"][e].min(axis=1)
            row = {"eta_meV": eta, "eta_over_W": float(eta / np.median(width)),
                   "mm_mean": float(mm.mean()), "mm_median": float(np.median(mm)),
                   "mm_p05": float(np.percentile(mm, 5)), "mm_p95": float(np.percentile(mm, 95)),
                   "cut_median_abs_error_over_W": float(np.median(error)),
                   "cut_fraction_within_0p05_W": float(np.mean(error < 0.05)),
                   "r_pred_median": float(np.median(r_pred)), "r_true_median": float(np.median(r_true)),
                   "r_other_median": float(np.median(r_other)),
                   "oracle_median_abs_error_over_W": float(np.median(oracle_error)),
                   "oracle_fraction_within_0p05_W": float(np.mean(oracle_error < 0.05)),
                   "oracle_median_contrast": float(np.median(contrast)),
                   "items": order, "maxmetric_first": [float(mm[first[i]]) for i in order],
                   "matched_energy_meV": matched_energy.tolist(), "abs_error_over_W": error.tolist(),
                   "r_pred": r_pred, "r_true": r_true, "r_other": [float(v) for v in r_other],
                   "oracle_energy_meV": oracle_energy.tolist(), "oracle_abs_error_over_W": oracle_error.tolist()}
            out["rows"].append(row)
            print(f"eta {eta:>4g} meV: MM {row['mm_mean']:.3f}, |dE|/W model {row['cut_median_abs_error_over_W']:.3f}"
                  f" oracle {row['oracle_median_abs_error_over_W']:.3f}, r pred {row['r_pred_median']:.2f}"
                  f" true {row['r_true_median']:.2f} other {row['r_other_median']:.2f}", flush=True)
    (out_dir / "broadening.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("inputs", "sample", "analyse"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--weights", type=Path, help="sample: folder with noise_model.pth and encoder.pth")
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "dcond64.json")
    parser.add_argument("--index", type=int, help="sample: index into ETAS")
    args = parser.parse_args()
    if args.stage == "inputs":
        inputs(args.out_dir, args.workers)
    elif args.stage == "sample":
        sample(args.out_dir, args.weights, args.index, args.config)
    else:
        analyse(args.out_dir, args.workers)


if __name__ == "__main__":
    main()
