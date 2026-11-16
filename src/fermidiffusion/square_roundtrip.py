"""Round trip for the square lattice: do predicted Fermi surfaces reproduce the QPI they were given?

As ``nbse2/roundtrip.py``: a prediction is matched to the closest entry (highest
MaxMetric among the TOP_K best-correlated) of a 17 x 13 grid in (t', t'') at 40 energies between
the 2 % and 98 % band quantiles, whose QPI is simulated with the training protocol and new
impurity configurations and correlated (Pearson r over the whole map) with the input QPI.

Test set only: one draw per test sample at every benchmark sigma (``r_pred`` against the clean
QPI, ``r_pred_input`` against the noisy input), with the references ``r_target``, ``r_true`` and
``r_other``. ``--test-examples`` keeps
the re-simulated QPI of every test sample at one sigma, for the figures.

    python -m fermidiffusion.square_roundtrip --run-dir results/square_lattice --dim 64   # CPU, ~5 min on 8 cores
    python -m fermidiffusion.square_roundtrip --run-dir results/square_lattice --test-examples
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import square_lattice as sq
from .benchmark import SIGMAS, TAGS, draw_file
from .metrics import maxmetric

TOP_K = 40
T2_GRID = np.linspace(0, 0.8, 17)
T3_GRID = np.linspace(0, 0.6, 13)
LIBRARY_ENERGIES = 40                      # between the 2 % and 98 % band quantiles
FERMI_ETA_FRACTION = 0.017


def target(fermi: np.ndarray) -> np.ndarray:
    """log A(k, E) scaled to [-1, 1], in float64."""
    t = np.log(np.asarray(fermi, dtype=np.float64))
    return 2.0 * (t - t.min()) / (t.max() - t.min()) - 1.0


def library_images(t2: float):
    entries, images = [], []
    for t3 in T3_GRID:
        eps = sq.dispersion([1.0, t2, t3], 256)
        width = eps.max() - eps.min()
        for energy in np.linspace(*np.quantile(eps, [0.02, 0.98]), LIBRARY_ENERGIES):
            entries.append((float(t2), float(t3), float(energy)))
            images.append(target(sq.fermi_surface(energy, FERMI_ETA_FRACTION * width, [1.0, t2, t3])))
    return entries, images


def simulated_qpi(job) -> np.ndarray:
    """QPI of hoppings at energy with impurity stream ``seed``."""
    hoppings, energy, seed = job
    eps = sq.dispersion(hoppings, 256)
    eta = sq.ETA_FRACTION * float(eps.max() - eps.min())
    rng = np.random.default_rng([seed, 99])
    total = np.zeros((sq.SIZE, sq.SIZE))
    for _ in range(sq.N_REALISATIONS):
        total += sq.qpi(sq.impurity_ldos(energy, eta, hoppings,
                                         sq.draw_impurities(rng, sq.N_IMPURITIES, sq.IMPURITY_WIDTH)))
    return total / sq.N_REALISATIONS


def corr(a, b) -> float:
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


class Library:
    def __init__(self, pool):
        entries, images = [], []
        for e, i in pool.map(library_images, T2_GRID):
            entries += e
            images += i
        self.entries, self.images = entries, np.asarray(images)
        flat = self.images.reshape(len(images), -1)
        flat = flat - flat.mean(axis=1, keepdims=True)
        self.flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)

    def match(self, image) -> tuple[int, float]:
        x = np.ravel(image) - np.mean(image)
        x = x / np.linalg.norm(x)
        candidates = np.argsort(self.flat @ x)[-TOP_K:]
        scores = [maxmetric(image, self.images[c]) for c in candidates]
        return int(candidates[int(np.argmax(scores))]), float(max(scores))

    def job(self, m: int, seed: int):
        t2, t3, energy = self.entries[m]
        return [1.0, t2, t3], energy, seed


def _load_test(run_dir: Path) -> dict:
    with np.load(run_dir / "dataset" / "test.npz", allow_pickle=False) as data:
        return {k: data[k] for k in ("qpi", "fermi", "hoppings", "energy")}


def _first_draws(path):
    """The benchmark draws, and the first draw of each test sample in test-item order."""
    with np.load(path, allow_pickle=False) as data:
        archive = {k: data[k] for k in ("predictions", "targets", "qpis", "dataset_indices", "maxmetric")}
    first = {}
    for k, i in enumerate(archive["dataset_indices"]):
        first.setdefault(int(i), k)
    return archive, first, sorted(first)


def test_set(run_dir: Path, dim: int, library: Library, pool) -> dict:
    test = _load_test(run_dir)
    n = len(test["qpi"])
    target_match = [library.match(target(f)) for f in test["fermi"]]
    q_target = pool.map(simulated_qpi, [library.job(m, 8000 + i) for i, (m, _) in enumerate(target_match)])
    q_true = pool.map(simulated_qpi, [(list(test["hoppings"][i]), float(test["energy"][i]), 9000 + i)
                                      for i in range(n)])
    out = {"r_target": [corr(q, test["qpi"][i]) for i, q in enumerate(q_target)],
           "r_true": [corr(q, test["qpi"][i]) for i, q in enumerate(q_true)],
           "r_other": [float(np.mean([corr(test["qpi"][j], test["qpi"][i]) for j in range(n) if j != i]))
                       for i in range(n)],
           "lib_mm_target": [m[1] for m in target_match], "sigmas": {}}
    for index, sigma in enumerate(SIGMAS):
        archive, first, order = _first_draws(draw_file(run_dir / f"dcond{dim}" / "benchmark", index))
        matches = [library.match(archive["predictions"][first[i]]) for i in order]
        q_pred = pool.map(simulated_qpi, [library.job(m, 7000 + 1000 * index + i) for i, (m, _) in zip(order, matches)])
        out["sigmas"][str(sigma)] = {
            "items": order, "maxmetric": [float(archive["maxmetric"][first[i]]) for i in order],
            "lib_mm_pred": [m[1] for m in matches],
            "r_pred": [corr(q, test["qpi"][i]) for q, i in zip(q_pred, order)],
            "r_pred_input": [corr(q, archive["qpis"][first[i]]) for q, i in zip(q_pred, order)]}
        print(f"sigma {sigma:g}: median r_pred {np.median(out['sigmas'][str(sigma)]['r_pred']):.3f}", flush=True)
    return out


def test_examples(run_dir: Path, dim: int, library: Library, pool, sigma_index: int = 0) -> Path:
    """The round trip of every test sample at one sigma, with its QPIs, written to
    dcond<dim>/benchmark/roundtrip_examples_sigma_<tag>.npz (same draws and impurity streams
    as roundtrip.json, so r reproduces r_pred)."""
    test = _load_test(run_dir)
    folder = run_dir / f"dcond{dim}" / "benchmark"
    archive, first, order = _first_draws(draw_file(folder, sigma_index))
    draws = [first[i] for i in order]
    matches = [library.match(archive["predictions"][k]) for k in draws]
    q_pred = pool.map(simulated_qpi, [library.job(m, 7000 + 1000 * sigma_index + i)
                                      for i, (m, _) in zip(order, matches)])
    path = folder / f"roundtrip_examples_sigma_{TAGS[sigma_index]}.npz"
    np.savez_compressed(path, items=np.asarray(order), draw=np.asarray(draws), sigma=SIGMAS[sigma_index],
                        r=np.array([corr(q, test["qpi"][i]) for q, i in zip(q_pred, order)]),
                        maxmetric=archive["maxmetric"][draws], lib_mm=np.array([m[1] for m in matches]),
                        matched=np.array([library.entries[m] for m, _ in matches]),
                        qpi=test["qpi"][order].astype(np.float32), input_qpi=archive["qpis"][draws],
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

        return task(Library(Pool), Pool)


def run(run_dir, dim: int, workers: int | None = None) -> Path:
    """Writes dcond<dim>/roundtrip.json in the run directory."""
    run_dir = Path(run_dir)
    result = _with_pool(workers, lambda library, pool: {
        "library_size": len(library.entries), "top_k": TOP_K, "test": test_set(run_dir, dim, library, pool)})
    path = run_dir / f"dcond{dim}" / "roundtrip.json"
    path.write_text(json.dumps(result) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, choices=(64, 256), default=64)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--test-examples", action="store_true",
                        help="only write roundtrip_examples_sigma_<tag>.npz for --sigma-index")
    parser.add_argument("--sigma-index", type=int, choices=range(len(SIGMAS)), default=0)
    args = parser.parse_args()
    if args.test_examples:
        print(_with_pool(args.workers, lambda library, pool: test_examples(args.run_dir, args.dim, library, pool,
                                                                           args.sigma_index)))
    else:
        print(run(args.run_dir, args.dim, args.workers))


if __name__ == "__main__":
    main()
