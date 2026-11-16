"""Round trip for NbSe2: do predicted Fermi surfaces reproduce the QPI they were given?

A prediction is an image, not a Hamiltonian, so it is matched to the closest entry (highest MaxMetric
among the TOP_K best-correlated) of a library of model Fermi surfaces: the 60
training Hamiltonians with their CDW and LIBRARY_NEW new ones, at
LIBRARY_ENERGIES band quantiles. The QPI of that entry is simulated with the
training protocol and new impurity configurations, and correlated (Pearson r
over the band pixels of the model input) with the QPI the model was given.

Test set: one draw per test sample at every benchmark noise level sigma, with r
against the clean test QPI (``r_pred``) and against the noisy input
(``r_pred_input``). References: the entry matched to the true target
(``r_target``), the true Hamiltonian re-simulated (``r_true``), and the mean r
with the other test samples' QPI (``r_other``). Experiment: EXPERIMENT_DRAWS
draws per measured map and branch, against the measured input.

    python -m fermidiffusion.nbse2.roundtrip --run-dir RUN --dim 64     # CPU, ~10 min on 16 cores
    python -m fermidiffusion.nbse2.roundtrip --run-dir RUN --examples 2 3 4 5   # median draws re-simulated
    python -m fermidiffusion.nbse2.roundtrip --run-dir RUN --test-examples      # every test sample, sigma = 0
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..benchmark import SIGMAS, TAGS, draw_file
from ..metrics import maxmetric
from . import dataset as ds
from .experiment import masks
from .model import G_BRAGG, Model, perturbed_hoppings

TOP_K = 40
LIBRARY_NEW = 140
LIBRARY_ENERGIES = np.linspace(0.02, 0.98, 40)    # band quantiles
LIBRARY_SEED = 20261015
EXPERIMENT_DRAWS = 10
BAND = masks()[1]


def target(fermi: np.ndarray) -> np.ndarray:
    """The diffusion target: log A(k, E) scaled to [-1, 1] (``data.prepare_target``)."""
    t = np.log(np.asarray(fermi, dtype=np.float64))
    return (2.0 * (t - t.min()) / (t.max() - t.min()) - 1.0).astype(np.float32)


@lru_cache(maxsize=8)
def model(seed: int, cdw: float) -> Model:
    return Model(perturbed_hoppings(seed)[0], cdw)


def library_hamiltonians() -> list[tuple[int, float]]:
    train = {(r["model_seed"], r["cdw_eV"]) for r in ds.plan("train")}
    rng = np.random.default_rng(LIBRARY_SEED)
    new = [(30000 + i, float(rng.uniform(*ds.CDW_RANGE))) for i in range(LIBRARY_NEW)]
    return sorted(train) + new


def library_images(hamiltonian):
    seed, cdw = hamiltonian
    m = model(seed, cdw)
    eta = np.mean(ds.ETA_FERMI_FRACTION) * m.bandwidth
    entries, images = [], []
    for q in LIBRARY_ENERGIES:
        energy = m.energy_quantile(q)
        entries.append((seed, cdw, energy))
        images.append(target(ds.fermi_canvas(m, energy, eta, ds.FERMI_EXTENT * G_BRAGG, ds.IMAGE_SIZE,
                                              ds.ORIENTATION_DEG)))
    return entries, images


def simulated_qpi(job) -> np.ndarray:
    """Model input QPI of library entry (seed, cdw, energy) with impurity stream ``sample_seed``."""
    seed, cdw, energy, sample_seed = job
    m = model(seed, cdw)
    return ds.simulate(m, energy, np.mean(ds.ETA_FERMI_FRACTION) * m.bandwidth, sample_seed)["qpi"]


def corr(a, b) -> float:
    a, b = np.asarray(a)[BAND] - np.mean(np.asarray(a)[BAND]), np.asarray(b)[BAND] - np.mean(np.asarray(b)[BAND])
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


class Library:
    def __init__(self, pool):
        entries, images = [], []
        for e, i in pool.map(library_images, library_hamiltonians()):
            entries += e
            images += i
        self.entries, self.images = entries, np.asarray(images)
        flat = self.images.reshape(len(images), -1).astype(np.float64)
        flat -= flat.mean(axis=1, keepdims=True)
        self.flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)

    def match(self, image) -> tuple[int, float]:
        x = np.ravel(image).astype(np.float64)
        x = (x - x.mean()) / np.linalg.norm(x - x.mean())
        candidates = np.argsort(self.flat @ x)[-TOP_K:]
        scores = [maxmetric(image, self.images[c]) for c in candidates]
        return int(candidates[int(np.argmax(scores))]), float(max(scores))


def test_set(run_dir: Path, dim: int, library: Library, pool) -> dict:
    with np.load(run_dir / "dataset" / "test.npz", allow_pickle=False) as data:
        test = {k: data[k] for k in ("qpi", "fermi", "model_seed", "cdw_eV", "energy_eV")}
    n = len(test["qpi"])
    target_match = [library.match(target(f)) for f in test["fermi"]]
    q_target = pool.map(simulated_qpi, [(*library.entries[m], 8000 + i) for i, (m, _) in enumerate(target_match)])
    q_true = pool.map(simulated_qpi, [(int(test["model_seed"][i]), float(test["cdw_eV"][i]),
                                       float(test["energy_eV"][i]), 9000 + i) for i in range(n)])
    out = {"r_target": [corr(q, test["qpi"][i]) for i, q in enumerate(q_target)],
           "r_true": [corr(q, test["qpi"][i]) for i, q in enumerate(q_true)],
           "r_other": [float(np.mean([corr(test["qpi"][j], test["qpi"][i]) for j in range(n) if j != i]))
                       for i in range(n)],
           "lib_mm_target": [m[1] for m in target_match], "sigmas": {}}
    for index, sigma in enumerate(SIGMAS):
        with np.load(draw_file(run_dir / f"dcond{dim}" / "benchmark", index), allow_pickle=False) as data:
            predictions, qpis, items, mm = data["predictions"], data["qpis"], data["dataset_indices"], data["maxmetric"]
        first = {}
        for k, i in enumerate(items):
            first.setdefault(int(i), k)
        order = sorted(first)
        matches = [library.match(predictions[first[i]]) for i in order]
        q_pred = pool.map(simulated_qpi, [(*library.entries[m], 7000 + 1000 * index + i)
                                          for i, (m, _) in zip(order, matches)])
        out["sigmas"][str(sigma)] = {
            "items": order, "maxmetric": [float(mm[first[i]]) for i in order],
            "lib_mm_pred": [m[1] for m in matches],
            "r_pred": [corr(q, test["qpi"][i]) for q, i in zip(q_pred, order)],
            "r_pred_input": [corr(q, qpis[first[i]]) for q, i in zip(q_pred, order)]}
        print(f"sigma {sigma:g}: median r_pred {np.median(out['sigmas'][str(sigma)]['r_pred']):.3f}", flush=True)
    return out


def experiment(run_dir: Path, dim: int, library: Library, pool) -> dict:
    out = {}
    for branch in ("c6sym", "raw"):
        path = run_dir / f"dcond{dim}" / "experiment" / branch / "posterior.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            samples, map_index, qpi, bias = data["samples"], data["map_index"], data["qpi"], data["bias_mV"]
        rows = []
        for i in range(len(qpi)):
            chosen = np.flatnonzero(map_index == i)[:EXPERIMENT_DRAWS]
            matches = [library.match(samples[k]) for k in chosen]
            q = pool.map(simulated_qpi, [(*library.entries[m], 6000 + int(k)) for k, (m, _) in zip(chosen, matches)])
            rows.append({"bias_mV": float(bias[i]), "r": [corr(s, qpi[i]) for s in q],
                         "lib_mm": [m[1] for m in matches],
                         "matched_energy_eV": [float(library.entries[m][2]) for m, _ in matches],
                         "matched_cdw_eV": [float(library.entries[m][1]) for m, _ in matches]})
            print(f"{branch} {bias[i]:.0f} mV: mean r {np.mean(rows[-1]['r']):.3f}", flush=True)
        out[branch] = rows
    return out


def experiment_examples(run_dir, dim: int, branch: str = "c6sym", maps=None) -> Path:
    """Re-simulates, for each measured map in ``maps`` (default: all), the draw with the
    median round-trip r of roundtrip.json, with the same impurity stream, and writes
    dcond<dim>/experiment/<branch>/roundtrip_examples.npz together with the
    measured input and the posterior mean and standard deviation of the map."""
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / f"dcond{dim}" / "roundtrip.json").read_text())["experiment"][branch]
    seeds = {cdw: seed for seed, cdw in library_hamiltonians()}
    folder = run_dir / f"dcond{dim}" / "experiment" / branch
    with np.load(folder / "posterior.npz", allow_pickle=False) as data:
        samples, map_index, qpi = data["samples"], data["map_index"], data["qpi"]
    maps = range(len(rows)) if maps is None else maps
    out = {key: [] for key in ("map_index", "bias_mV", "draw", "r", "r_all", "seed", "cdw_eV", "energy_eV",
                               "simulated_qpi", "sample", "measured_qpi", "posterior_mean", "posterior_std")}
    for i in maps:
        row = rows[i]
        chosen = np.flatnonzero(map_index == i)[:EXPERIMENT_DRAWS]
        j = int(np.argsort(row["r"])[len(row["r"]) // 2])
        k, cdw, energy = int(chosen[j]), row["matched_cdw_eV"][j], row["matched_energy_eV"][j]
        simulated = simulated_qpi((seeds[cdw], cdw, energy, 6000 + k))
        draws = samples[map_index == i]
        for key, value in (("map_index", i), ("bias_mV", row["bias_mV"]), ("draw", k), ("r", corr(simulated, qpi[i])),
                           ("r_all", row["r"]), ("seed", seeds[cdw]), ("cdw_eV", cdw), ("energy_eV", energy),
                           ("simulated_qpi", simulated), ("sample", samples[k]), ("measured_qpi", qpi[i]),
                           ("posterior_mean", draws.mean(axis=0)), ("posterior_std", draws.std(axis=0))):
            out[key].append(value)
    path = folder / "roundtrip_examples.npz"
    np.savez_compressed(path, **{key: np.asarray(value) for key, value in out.items()})
    return path


def test_examples(run_dir: Path, dim: int, library: Library, pool, sigma_index: int = 0) -> Path:
    """The round trip of every test sample at one sigma, with its QPIs, written to
    dcond<dim>/benchmark/roundtrip_examples_sigma_<tag>.npz (same draws and impurity streams
    as roundtrip.json, so r reproduces r_pred)."""
    with np.load(run_dir / "dataset" / "test.npz", allow_pickle=False) as data:
        qpi = data["qpi"]
    folder = run_dir / f"dcond{dim}" / "benchmark"
    with np.load(draw_file(folder, sigma_index), allow_pickle=False) as data:
        archive = {k: data[k] for k in ("predictions", "targets", "qpis", "dataset_indices", "maxmetric")}
    first = {}
    for k, i in enumerate(archive["dataset_indices"]):
        first.setdefault(int(i), k)
    order = sorted(first)
    draws = [first[i] for i in order]
    matches = [library.match(archive["predictions"][k]) for k in draws]
    entries = [library.entries[m] for m, _ in matches]
    q_pred = pool.map(simulated_qpi, [(*e, 7000 + 1000 * sigma_index + i) for i, e in zip(order, entries)])
    path = folder / f"roundtrip_examples_sigma_{TAGS[sigma_index]}.npz"
    np.savez_compressed(path, items=np.asarray(order), draw=np.asarray(draws), sigma=SIGMAS[sigma_index],
                        r=np.array([corr(q, qpi[i]) for q, i in zip(q_pred, order)]),
                        maxmetric=archive["maxmetric"][draws], lib_mm=np.array([m[1] for m in matches]),
                        matched_seed=np.array([e[0] for e in entries]), matched_cdw_eV=np.array([e[1] for e in entries]),
                        matched_energy_eV=np.array([e[2] for e in entries]),
                        qpi=qpi[order].astype(np.float32), input_qpi=archive["qpis"][draws],
                        simulated_qpi=np.asarray(q_pred, dtype=np.float32),
                        target=archive["targets"][draws], prediction=archive["predictions"][draws])
    return path


def _with_pool(workers, task):
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        class Pool:  # list-returning map with a sensible chunk size
            @staticmethod
            def map(f, jobs):
                jobs = list(jobs)
                return list(executor.map(f, jobs, chunksize=max(1, len(jobs) // (4 * workers))))

        return task(Pool)


def run(run_dir, dim: int, workers: int | None = None) -> Path:
    """Writes dcond<dim>/roundtrip.json in the run directory."""
    run_dir = Path(run_dir)

    def task(pool):
        library = Library(pool)
        return {"library_size": len(library.entries), "top_k": TOP_K,
                "test": test_set(run_dir, dim, library, pool),
                "experiment": experiment(run_dir, dim, library, pool)}

    result = _with_pool(workers, task)
    path = run_dir / f"dcond{dim}" / "roundtrip.json"
    path.write_text(json.dumps(result) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, choices=(64, 256), default=64)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--examples", nargs="*", type=int, metavar="MAP",
                        help="only write roundtrip_examples.npz for these measured maps (none given: all)")
    parser.add_argument("--branch", choices=("c6sym", "raw"), default="c6sym")
    parser.add_argument("--test-examples", action="store_true",
                        help="only write dcond<dim>/benchmark/roundtrip_examples_sigma_<tag>.npz for --sigma-index")
    parser.add_argument("--sigma-index", type=int, choices=range(len(SIGMAS)), default=0)
    args = parser.parse_args()
    if args.test_examples:
        print(_with_pool(args.workers, lambda pool: test_examples(args.run_dir, args.dim, Library(pool), pool,
                                                                  args.sigma_index)))
    elif args.examples is not None:
        print(experiment_examples(args.run_dir, args.dim, args.branch, args.examples or None))
    else:
        print(run(args.run_dir, args.dim, args.workers))


if __name__ == "__main__":
    main()
