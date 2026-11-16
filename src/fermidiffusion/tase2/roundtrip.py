"""Round trip for TaSe2 (12-shell or chiral model): do predicted Fermi surfaces reproduce the QPI?

As ``nbse2/roundtrip.py``. A prediction is matched
to the closest entry (highest MaxMetric among the TOP_K best-correlated) of a library of model
Fermi surfaces: the 60 training Hamiltonians of the run's model and LIBRARY_NEW new ones, at
LIBRARY_ENERGIES band quantiles, in both CDW enantiomers. That entry's QPI is simulated with the
training protocol and new impurity configurations and correlated (Pearson r over the whole
64 x 64 map; the TaSe2 inputs are not masked) with the QPI the model was given.

Test set: one draw per test sample at every benchmark sigma (``r_pred`` against the clean QPI,
``r_pred_input`` against the noisy input), with the references ``r_target``, ``r_true`` and
``r_other``. Experiment: EXPERIMENT_DRAWS draws per measured map and branch.

    python -m fermidiffusion.tase2.roundtrip --run-dir RUN --dim 64 --model chiral    # CPU, ~15 min on 16 cores
    python -m fermidiffusion.tase2.roundtrip --run-dir RUN --model chiral --examples  # median draws re-simulated
    python -m fermidiffusion.tase2.roundtrip --run-dir RUN --model chiral --test-examples  # every test sample, sigma = 0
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
from .model import MODELS, band_energy_quantile
from .tmatrix import fermi_canvas

TOP_K = 40
LIBRARY_NEW = 140
LIBRARY_ENERGIES = np.linspace(0.02, 0.98, 40)    # band quantiles
EXPERIMENT_DRAWS = 10
ETA_FERMI = float(np.mean(ds.ETA_FERMI_RANGE))    # meV


def target(fermi: np.ndarray) -> np.ndarray:
    """The diffusion target: log A(k, E) scaled to [-1, 1] (``data.prepare_target``)."""
    t = np.log(np.asarray(fermi, dtype=np.float64))
    return (2.0 * (t - t.min()) / (t.max() - t.min()) - 1.0).astype(np.float32)


@lru_cache(maxsize=8)
def hoppings(model: str, seed: int) -> dict:
    return MODELS[model](seed)[0]


def library_images(job):
    model, seed = job
    t = hoppings(model, seed)
    entries, images = [], []
    for q in LIBRARY_ENERGIES:
        energy = band_energy_quantile(t, q)[0]
        for mirror in (False, True):
            entries.append((model, seed, energy, mirror))
            images.append(target(fermi_canvas(energy, ETA_FERMI, t, mirror)))
    return entries, images


def simulated_qpi(job) -> np.ndarray:
    """QPI of library entry (model, seed, energy, mirror) with impurity stream ``sample_seed``."""
    model, seed, energy, mirror, sample_seed = job
    return ds.simulate(hoppings(model, seed), energy, ETA_FERMI, mirror, sample_seed)["qpi"]


def corr(a, b) -> float:
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


class Library:
    def __init__(self, model: str, pool):
        seeds = [ds.SPLITS["train"]["model_seed_base"] + i for i in range(ds.SPLITS["train"]["n_models"])]
        seeds += [30000 + i for i in range(LIBRARY_NEW)]
        entries, images = [], []
        for e, i in pool.map(library_images, [(model, s) for s in seeds]):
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


def test_set(run_dir: Path, dim: int, model: str, library: Library, pool) -> dict:
    with np.load(run_dir / "dataset" / "test.npz", allow_pickle=False) as data:
        test = {k: data[k] for k in ("qpi", "fermi", "model_seed", "energy_meV", "mirror")}
    n = len(test["qpi"])
    target_match = [library.match(target(f)) for f in test["fermi"]]
    q_target = pool.map(simulated_qpi, [(*library.entries[m], 8000 + i) for i, (m, _) in enumerate(target_match)])
    q_true = pool.map(simulated_qpi, [(model, int(test["model_seed"][i]), float(test["energy_meV"][i]),
                                       bool(test["mirror"][i]), 9000 + i) for i in range(n)])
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
                         "matched_seed": [int(library.entries[m][1]) for m, _ in matches],
                         "matched_energy_meV": [float(library.entries[m][2]) for m, _ in matches],
                         "matched_mirror": [bool(library.entries[m][3]) for m, _ in matches]})
            print(f"{branch} {bias[i]:.0f} mV: mean r {np.mean(rows[-1]['r']):.3f}", flush=True)
        out[branch] = rows
    return out


def _example(job):
    model, i, k, seed, energy, mirror = job
    return i, simulated_qpi((model, seed, energy, mirror, 6000 + k))


def experiment_examples(run_dir, dim: int, model: str, branch: str = "c6sym", maps=None,
                        workers: int | None = None) -> Path:
    """Re-simulates, for each measured map in ``maps`` (default: all), the draw with the median
    round-trip r of roundtrip.json, with the same impurity stream, and writes
    dcond<dim>/experiment/<branch>/roundtrip_examples.npz with the measured input, that draw,
    and the posterior mean and standard deviation of the map."""
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / f"dcond{dim}" / "roundtrip.json").read_text())["experiment"][branch]
    folder = run_dir / f"dcond{dim}" / "experiment" / branch
    with np.load(folder / "posterior.npz", allow_pickle=False) as data:
        samples, map_index, qpi = data["samples"], data["map_index"], data["qpi"]
    maps = list(range(len(rows))) if maps is None else list(maps)
    jobs, picked = [], {}
    for i in maps:
        row = rows[i]
        chosen = np.flatnonzero(map_index == i)[:EXPERIMENT_DRAWS]
        j = int(np.argsort(row["r"])[len(row["r"]) // 2])
        picked[i] = (int(chosen[j]), j)
        jobs.append((model, i, int(chosen[j]), row["matched_seed"][j], row["matched_energy_meV"][j],
                     row["matched_mirror"][j]))
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        simulated = dict(executor.map(_example, jobs))
    out = {key: [] for key in ("map_index", "bias_mV", "draw", "r", "r_all", "seed", "energy_meV", "mirror",
                               "simulated_qpi", "sample", "measured_qpi", "posterior_mean", "posterior_std")}
    for i in maps:
        k, j = picked[i]
        row, draws = rows[i], samples[map_index == i]
        for key, value in (("map_index", i), ("bias_mV", row["bias_mV"]), ("draw", k),
                           ("r", corr(simulated[i], qpi[i])), ("r_all", row["r"]), ("seed", row["matched_seed"][j]),
                           ("energy_meV", row["matched_energy_meV"][j]), ("mirror", row["matched_mirror"][j]),
                           ("simulated_qpi", simulated[i]), ("sample", samples[k]), ("measured_qpi", qpi[i]),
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
                        matched_seed=np.array([e[1] for e in entries]), matched_energy_meV=np.array([e[2] for e in entries]),
                        matched_mirror=np.array([e[3] for e in entries]),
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


def run(run_dir, dim: int, model: str, workers: int | None = None) -> Path:
    """Writes dcond<dim>/roundtrip.json in the run directory."""
    run_dir = Path(run_dir)

    def task(pool):
        library = Library(model, pool)
        return {"model": model, "library_size": len(library.entries), "top_k": TOP_K,
                "test": test_set(run_dir, dim, model, library, pool),
                "experiment": experiment(run_dir, dim, library, pool)}

    result = _with_pool(workers, task)
    path = run_dir / f"dcond{dim}" / "roundtrip.json"
    path.write_text(json.dumps(result) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, choices=(64, 256), default=64)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--examples", nargs="*", type=int, metavar="MAP",
                        help="only write roundtrip_examples.npz for these measured maps (none given: all)")
    parser.add_argument("--branch", choices=("c6sym", "raw"), default="c6sym")
    parser.add_argument("--test-examples", action="store_true",
                        help="only write dcond<dim>/benchmark/roundtrip_examples_sigma_<tag>.npz for --sigma-index")
    parser.add_argument("--sigma-index", type=int, choices=range(len(SIGMAS)), default=0)
    args = parser.parse_args()
    if args.test_examples:
        print(_with_pool(args.workers, lambda pool: test_examples(args.run_dir, args.dim, Library(args.model, pool),
                                                                  pool, args.sigma_index)))
    elif args.examples is not None:
        print(experiment_examples(args.run_dir, args.dim, args.model, args.branch, args.examples or None, args.workers))
    else:
        print(run(args.run_dir, args.dim, args.model, args.workers))


if __name__ == "__main__":
    main()
