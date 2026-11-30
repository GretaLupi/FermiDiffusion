"""Mirrored square lattice: the paper's square-lattice benchmark with t' and t'' of both signs.

With the dispersion of ``square_lattice`` (code sign convention), the sublattice sign flip maps
H(t', t'') + V onto -[H(-t', -t'') - V], so with symmetric impurity potentials the disorder-averaged
QPI of (t', t'', E) and of (-t', -t'', -E) are the same, while the Fermi surface is the same contour
shifted by (pi, pi) (an electron pocket at Gamma becomes a hole pocket at M). Every Hamiltonian is
sampled together with its mirror, so every map of the dataset is two-fold degenerate by construction,
and the box t' in (-0.8, 0.8), t'' in (-0.6, 0.6) is a broader band-structure family than the paper's
(0, 0.8) x (0, 0.6), at the same sampling density (720 Hamiltonians on four times the area).

Each Hamiltonian gets the paper's four energies between the 4 % and 96 % band quantiles and E = 0;
its mirror gets the opposite energies and the same Fermi-surface broadening, so the target of the
mirror is exactly the target rolled by (32, 32) pixels. Splits are by pair (both mirrors in the same split).

Stages, through scripts/pipeline.py --system square_mirrored (GPU stages need CUDA):

    dataset                 sample, simulate (parallel over SLURM_CPUS_PER_TASK), split, gates (CPU)
    benchmark  --index J    J = 0..7: sigma SIGMAS[J] (300 draws; J = 0: the first half of the test set),
                            J = 8: sigma = 0 on the second half of the test set (GPU)
    degeneracy --index K    K = 0..7: shard K of the degeneracy set, 120 test maps x 20 draws (GPU)
    roundtrip               merge sigma = 0, the paper's round trip with the mirrored library, the extra
                            sigmas, library matches of every draw, random-cut reference (CPU)
    baselines               lookup, top-10 lookup, small U-Net and energy CNN (paper and wide noise) (GPU)
    analysis                every metric of the comparison, analysis.json (CPU)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

from . import square_lattice as sq
from .metrics import adjacent_energy_correlation, maxmetric, maxmetric_sets, top_set
from .utils import sha256

SEED = 20261124
N_PAIRS = 360
T2_RANGE = (-0.8, 0.8)
T3_RANGE = (-0.6, 0.6)
N_ENERGIES = 4                       # band-quantile energies per Hamiltonian, plus E = 0
N_VALIDATION_PAIRS = N_TEST_PAIRS = 60

# benchmark: indices 0..3 are the paper's sigmas with the paper's file names (benchmark.TAGS)
SIGMAS = (0.0, 0.05, 0.1, 5.0, 0.2, 0.5, 1.0, 2.0)
TAGS = ("0", "0p05", "0p1", "5", "0p2", "0p5", "1", "2")
N_DRAWS = 300
BATCH_SIZE = 10
BENCH_SEED = 20261125
N_BENCH_JOBS = 9

# degeneracy set: per test pair one member (at random), at E = 0 and at one other energy
DEGENERACY_DRAWS = 20
DEGENERACY_SHARDS = 8
DEGENERACY_SEED = 20261126

# round-trip library over the mirrored box, with the paper's spacing (0.05 in t' and t'')
T2_GRID = np.linspace(-0.8, 0.8, 33)
T3_GRID = np.linspace(-0.6, 0.6, 25)
LIBRARY_ENERGIES = 40
ENERGY_GROUPS = 8


def workers() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))


def roll(image: np.ndarray) -> np.ndarray:
    """The Fermi-surface image of the mirror partner: the same image shifted by (pi, pi)."""
    return np.roll(image, (sq.SIZE // 2, sq.SIZE // 2), axis=(-2, -1))


def unit_target(fermi: np.ndarray) -> np.ndarray:
    """log A scaled to [-1, 1] per image, in float64 (square_roundtrip.target)."""
    t = np.log(np.asarray(fermi, dtype=np.float64))
    lo = t.reshape(len(t), -1).min(1)[:, None, None] if t.ndim == 3 else t.min()
    hi = t.reshape(len(t), -1).max(1)[:, None, None] if t.ndim == 3 else t.max()
    return 2.0 * (t - lo) / (hi - lo) - 1.0


def unit_qpi(qpi: np.ndarray) -> np.ndarray:
    q = np.asarray(qpi, dtype=np.float64)
    flat = q.reshape(len(q), -1)
    lo, hi = flat.min(1)[:, None], flat.max(1)[:, None]
    return (2.0 * (flat - lo) / (hi - lo) - 1.0).reshape(q.shape)


def normalized_rows(maps: np.ndarray) -> np.ndarray:
    flat = np.asarray(maps, dtype=np.float64).reshape(len(maps), -1)
    flat = flat - flat.mean(1, keepdims=True)
    return flat / np.linalg.norm(flat, axis=1, keepdims=True)


# ---------------------------------------------------------------- dataset ----
def sample_pairs(n_pairs: int | None = None, seed: int = SEED) -> dict[str, np.ndarray]:
    n_pairs = N_PAIRS if n_pairs is None else n_pairs
    rng = np.random.default_rng(seed)
    keys = ("hamiltonian_id", "pair_id", "member", "energy_index", "hoppings", "energy", "is_zero",
            "eta_fermi_fraction")
    rows = {key: [] for key in keys}
    seen = set()
    for pair in range(n_pairs):
        while True:
            t2, t3 = float(rng.uniform(*T2_RANGE)), float(rng.uniform(*T3_RANGE))
            key = (round(t2, 6), round(t3, 6))
            if key not in seen and (-key[0], -key[1]) not in seen:
                seen.add(key)
                break
        eps = sq.dispersion([1.0, t2, t3], sq.BAND_MESH)
        lo, hi = np.quantile(eps, sq.QUANTILE_RANGE)
        step = (hi - lo) / N_ENERGIES
        energies = list(lo + (np.arange(N_ENERGIES) + rng.uniform(0.0, 1.0)) * step) + [0.0]
        fractions = rng.uniform(*sq.ETA_FERMI_FRACTION, size=len(energies))
        for member, sign in ((0, 1.0), (1, -1.0)):
            for k, (energy, fraction) in enumerate(zip(energies, fractions)):
                rows["hamiltonian_id"].append(2 * pair + member)
                rows["pair_id"].append(pair)
                rows["member"].append(member)
                rows["energy_index"].append(k)
                rows["hoppings"].append([1.0, sign * t2, sign * t3])
                rows["energy"].append(0.0 if k == N_ENERGIES else float(sign * energy))
                rows["is_zero"].append(k == N_ENERGIES)
                rows["eta_fermi_fraction"].append(float(fraction))
    dtypes = {"hoppings": float, "energy": float, "eta_fermi_fraction": float, "is_zero": bool}
    return {key: np.asarray(value, dtype=dtypes.get(key, np.int64)) for key, value in rows.items()}


def _simulate_row(job):
    """QPI (mean of |FFT drho| over impurity configurations), Fermi surface and first LDOS of one row,
    as square_lattice.simulate but with the Fermi-surface broadening given by the plan."""
    index, energy, hoppings, eta_fermi_fraction = job
    eps = sq.dispersion(hoppings, sq.BAND_MESH)
    width = float(eps.max() - eps.min())
    eta = sq.ETA_FRACTION * width
    rng = np.random.default_rng([SEED, index])
    total, first = np.zeros((sq.SIZE, sq.SIZE)), None
    for _ in range(sq.N_REALISATIONS):
        rho = sq.impurity_ldos(energy, eta, hoppings, sq.draw_impurities(rng, sq.N_IMPURITIES, sq.IMPURITY_WIDTH))
        total += sq.qpi(rho)
        first = rho if first is None else first
    eta_fermi = eta_fermi_fraction * width
    return total / sq.N_REALISATIONS, sq.fermi_surface(energy, eta_fermi, hoppings), first, eta, eta_fermi, width


def simulate(plan: dict, n_workers: int | None = None) -> dict[str, np.ndarray]:
    jobs = [(i, float(e), list(h), float(f)) for i, (e, h, f) in
            enumerate(zip(plan["energy"], plan["hoppings"], plan["eta_fermi_fraction"]))]
    n_workers = n_workers or workers()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_simulate_row, jobs, chunksize=max(1, len(jobs) // (8 * n_workers))))
    keys = ("qpi", "fermi", "ldos", "eta_ldos", "eta_fermi", "bandwidth")
    arrays = {key: np.asarray([r[k] for r in results]) for k, key in enumerate(keys)}
    count = len(jobs)
    arrays.update({key: value for key, value in plan.items() if key != "eta_fermi_fraction"})
    arrays.update(sample_seed=np.arange(count), nimp=np.full(count, sq.N_IMPURITIES),
                  n_realisations=np.full(count, sq.N_REALISATIONS),
                  impurity_width=np.full(count, sq.IMPURITY_WIDTH))
    return arrays


def split_by_pair(base_points: np.ndarray, seed: int = SEED, n_validation: int | None = None,
                  n_test: int | None = None) -> dict[str, np.ndarray]:
    """Pair indices per split; both members of every held-out pair strictly inside the convex hull of
    the training Hamiltonians in (t', t''), as square_lattice.split_by_hamiltonian."""
    n_validation = N_VALIDATION_PAIRS if n_validation is None else n_validation
    n_test = N_TEST_PAIRS if n_test is None else n_test
    rng = np.random.default_rng(seed)
    n = len(base_points)
    points = np.concatenate([base_points, -base_points])           # pair p: rows p and p + n
    hull = set(ConvexHull(points).vertices.tolist())
    interior = np.array([p for p in range(n) if p not in hull and p + n not in hull])
    for _ in range(500):
        shuffled = rng.permutation(interior)
        held = {"validation": np.sort(shuffled[:n_validation]),
                "test": np.sort(shuffled[n_validation:n_validation + n_test])}
        held_all = np.concatenate(list(held.values()))
        train = np.array([p for p in range(n) if p not in set(held_all.tolist())])
        tri = Delaunay(np.concatenate([points[train], points[train + n]]))
        if np.all(tri.find_simplex(np.concatenate([points[held_all], points[held_all + n]])) >= 0):
            return {"train": train, **held}
    raise RuntimeError("could not find a split with every held-out pair interior")


def partner_index(part: dict) -> np.ndarray:
    """Row of the mirror partner (same pair and energy index, other member) within one split file."""
    lookup = {(int(p), int(m), int(k)): i for i, (p, m, k) in
              enumerate(zip(part["pair_id"], part["member"], part["energy_index"]))}
    return np.array([lookup[(int(p), 1 - int(m), int(k))] for p, m, k in
                     zip(part["pair_id"], part["member"], part["energy_index"])], dtype=np.int64)


def quality_checks(train: dict, test: dict, seed: int = SEED) -> dict:
    """The paper's two gates (square_lattice.quality_checks): the adjacent-energy gate on the four
    band-quantile energies (as in the paper; with E = 0 added it is recorded but not gated), and the
    coverage of test Fermi surfaces by training ones. Plus the partner check: QPI of mirror partners
    against the QPI of the same Hamiltonian at a neighbouring energy."""
    quantile = ~train["is_zero"]
    adjacent = adjacent_energy_correlation(train["qpi"][quantile], train["hamiltonian_id"][quantile],
                                           train["energy"][quantile])
    adjacent_all = adjacent_energy_correlation(train["qpi"], train["hamiltonian_id"], train["energy"])
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(test["fermi"]), min(sq.COVERAGE_SAMPLES, len(test["fermi"])), replace=False)
    train_sets = [top_set(np.log(f.astype(float))) for f in train["fermi"]]
    coverage = float(np.mean([max(maxmetric_sets(t, top_set(np.log(test["fermi"][i].astype(float))))
                                  for t in train_sets) for i in probe]))
    z = normalized_rows(test["qpi"])
    partner = partner_index(test)
    r_partner = np.sum(z * z[partner], axis=1)
    fs = np.log(test["fermi"].astype(float))
    exact = float(np.max(np.abs(test["fermi"][partner] - roll(test["fermi"]))) / float(np.max(test["fermi"])))
    mm_partner = [maxmetric(fs[i], fs[partner[i]]) for i in range(len(fs))]
    return {"adjacent_energy_qpi_correlation": {"value": adjacent, "max": sq.MAX_ADJACENT_CORRELATION,
                                                "pass": adjacent <= sq.MAX_ADJACENT_CORRELATION,
                                                "with_E0_not_gated": adjacent_all},
            "test_coverage_by_training_fermi_surfaces": {"value": coverage, "min": sq.MIN_COVERAGE,
                                                         "pass": coverage >= sq.MIN_COVERAGE},
            "partners_test_set": {"median_r_qpi": float(np.median(r_partner)),
                                  "p5_r_qpi": float(np.percentile(r_partner, 5)),
                                  "max_rel_diff_fermi_vs_rolled": exact,
                                  "median_maxmetric_fermi_partner": float(np.median(mm_partner)),
                                  "share_maxmetric_below_0.3": float(np.mean(np.asarray(mm_partner) < 0.3))}}


def build_dataset(output_dir, n_workers: int | None = None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = sample_pairs()
    arrays = simulate(plan, n_workers)
    base = np.array([arrays["hoppings"][(arrays["pair_id"] == p) & (arrays["member"] == 0)][0, 1:3]
                     for p in range(N_PAIRS)])
    metadata = json.dumps({"units": "energies in units of t1 (square_lattice sign convention)", "size": sq.SIZE,
                           "eta_fraction": sq.ETA_FRACTION, "eta_fermi_fraction": sq.ETA_FERMI_FRACTION,
                           "n_impurities": sq.N_IMPURITIES, "impurity_width": sq.IMPURITY_WIDTH,
                           "n_realisations": sq.N_REALISATIONS, "seed": SEED, "mirrored": True,
                           "t2_range": T2_RANGE, "t3_range": T3_RANGE, "n_pairs": N_PAIRS,
                           "energies": f"{N_ENERGIES} between band quantiles {sq.QUANTILE_RANGE} and E = 0"})
    for name, pairs in split_by_pair(base).items():
        rows = np.concatenate([np.flatnonzero((arrays["pair_id"] == p) & (arrays["member"] == m))
                               for p in pairs for m in (0, 1)])
        part = {key: value[rows] for key, value in arrays.items()}
        part["partner"] = partner_index(part)
        np.savez_compressed(output_dir / f"{name}.npz", **part, split=np.full(len(rows), name),
                            metadata_json=np.asarray(metadata))
    return describe(output_dir)


def load(path, keys=None) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


def describe(dataset_dir) -> dict:
    dataset_dir = Path(dataset_dir)
    parts, files = {}, {}
    for name in ("train", "validation", "test"):
        path = dataset_dir / f"{name}.npz"
        parts[name] = load(path, ("qpi", "fermi", "energy", "hamiltonian_id", "pair_id", "member",
                                  "energy_index", "is_zero"))
        files[name] = {"samples": len(parts[name]["qpi"]), "pairs": int(len(np.unique(parts[name]["pair_id"]))),
                       "hamiltonians": sorted(int(k) for k in np.unique(parts[name]["hamiltonian_id"])),
                       "sha256": sha256(path)}
    report = {"files": files, "gates": quality_checks(parts["train"], parts["test"])}
    (dataset_dir / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    failed = {k: v for k, v in report["gates"].items() if "pass" in v and not v["pass"]}
    if failed:
        raise SystemExit(f"dataset failed its quality gates: {failed}")
    return report


# -------------------------------------------------------------- sampling ----
def draw_file(folder, sigma_index: int, part: int | None = None) -> Path:
    suffix = "" if part is None else f"_part{part}"
    return Path(folder) / f"maxmetric_sigma_{TAGS[sigma_index]}{suffix}.npz"


def benchmark_job(index: int, n_test: int) -> tuple[int, np.ndarray, int | None]:
    """(sigma index, test indices, part) of benchmark job ``index``."""
    halves = np.array_split(np.arange(n_test), 2)
    if index == 0:
        return 0, halves[0], 0
    if index == N_BENCH_JOBS - 1:
        return 0, halves[1], 1
    rng = np.random.default_rng(BENCH_SEED)
    return index, np.sort(rng.choice(n_test, min(N_DRAWS, n_test), replace=False)), None


def _device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("FD_ALLOW_CPU") == "1":            # local smoke tests only
        return torch.device("cpu")
    raise RuntimeError("sampling needs a GPU")


def _draw(config, weights, qpis: np.ndarray, seed: int, label: str) -> np.ndarray:
    import torch
    from .model import GlobalNoise, load_trained

    device = _device()
    ddpm, noise_model, encoder = load_trained(config, weights, device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    out = []
    with torch.no_grad():
        for start in range(0, len(qpis), BATCH_SIZE):
            q = torch.from_numpy(qpis[start:start + BATCH_SIZE, None]).to(device)
            out.append(ddpm.sample(noise_model, encoder(q), config["sampling"]["guidance_scale"],
                                   GlobalNoise())[:, 0].cpu().numpy().astype(np.float32))
            print(f"{label}: {start + len(q)}/{len(qpis)}", flush=True)
    return np.concatenate(out)


def sample_benchmark(config: dict, weights, test_path, index: int, output_dir) -> Path:
    """As benchmark.sample: the scaled test QPI perturbed as c -> c (1 + sigma m) + sigma a and scaled
    again, one draw per listed test sample."""
    import torch
    from .data import perturb_qpi, prepare_target, to_unit_range

    test = load(test_path, ("qpi", "fermi"))
    sigma_index, indices, part = benchmark_job(index, len(test["qpi"]))
    sigma = SIGMAS[sigma_index]
    targets = np.stack([prepare_target(torch.from_numpy(test["fermi"][i].astype(np.float32))).numpy()
                        for i in indices]).astype(np.float32)
    generator = torch.Generator().manual_seed(BENCH_SEED + 100000 * index)
    qpis = np.stack([perturb_qpi(to_unit_range(torch.from_numpy(test["qpi"][i].astype(np.float32))),
                                 sigma, generator).numpy() for i in indices]).astype(np.float32)
    predictions = _draw(config, weights, qpis, BENCH_SEED + 1000000 * index, f"sigma={sigma:g}")
    path = draw_file(output_dir, sigma_index, part)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, targets=targets, qpis=qpis, dataset_indices=indices,
                        maxmetric=np.asarray([maxmetric(p, t) for p, t in zip(predictions, targets)]),
                        partner_maxmetric=np.asarray([maxmetric(p, roll(t)) for p, t in zip(predictions, targets)]),
                        sigma=np.asarray(sigma), guidance_scale=np.asarray(config["sampling"]["guidance_scale"]),
                        seed=np.asarray(BENCH_SEED))
    return path


def merge_sigma0(folder) -> Path:
    """The two sigma = 0 halves as one draw file (one draw per test sample)."""
    path = draw_file(folder, 0)
    parts = [load(draw_file(folder, 0, k)) for k in (0, 1)]
    merged = {k: (np.concatenate([p[k] for p in parts]) if parts[0][k].ndim else parts[0][k]) for k in parts[0]}
    np.savez_compressed(path, **merged)
    return path


def benchmark_inputs(folder, sigma_index: int, keys=("qpis", "dataset_indices")) -> dict:
    """Arrays of one sigma's draw file. Sigma = 0 is read from its two halves, in the order merge_sigma0 joins
    them: the round trip writes the merged file and may run at the same time as the baselines."""
    if sigma_index == 0:
        parts = [load(draw_file(folder, 0, k), keys) for k in (0, 1)]
        return {key: np.concatenate([p[key] for p in parts]) for key in keys}
    return load(draw_file(folder, sigma_index), keys)


def degeneracy_inputs(test: dict) -> np.ndarray:
    """Test rows of the degeneracy set: per pair one member at random, at E = 0 and at one other energy."""
    rng = np.random.default_rng(DEGENERACY_SEED)
    rows = []
    for pair in np.unique(test["pair_id"]):
        member = int(rng.integers(2))
        mine = np.flatnonzero((test["pair_id"] == pair) & (test["member"] == member))
        zero = [i for i in mine if test["is_zero"][i]]
        other = [i for i in mine if not test["is_zero"][i]]
        rows += [zero[0], int(rng.choice(other))]
    return np.asarray(rows, dtype=np.int64)


def sample_degeneracy(config: dict, weights, test_path, index: int, output_dir) -> Path:
    from .data import prepare_target, to_unit_range
    import torch

    test = load(test_path, ("qpi", "fermi", "pair_id", "member", "is_zero"))
    rows = degeneracy_inputs(test)
    maps = np.array_split(np.arange(len(rows)), DEGENERACY_SHARDS)[index]
    items = np.repeat(rows[maps], DEGENERACY_DRAWS)
    qpis = np.stack([to_unit_range(torch.from_numpy(test["qpi"][i].astype(np.float32))).numpy()
                     for i in items]).astype(np.float32)
    targets = np.stack([prepare_target(torch.from_numpy(test["fermi"][i].astype(np.float32))).numpy()
                        for i in items]).astype(np.float32)
    predictions = _draw(config, weights, qpis, DEGENERACY_SEED + 1000000 * index, f"degeneracy {index}")
    path = Path(output_dir) / f"draws_{index:02d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, targets=targets, qpis=qpis, dataset_indices=items,
                        map_index=np.repeat(maps, DEGENERACY_DRAWS),
                        maxmetric=np.asarray([maxmetric(p, t) for p, t in zip(predictions, targets)]),
                        partner_maxmetric=np.asarray([maxmetric(p, roll(t)) for p, t in zip(predictions, targets)]))
    return path


# ------------------------------------------------------------- round trip ----
def _library_images(t2: float):
    from .square_roundtrip import FERMI_ETA_FRACTION, target
    entries, images = [], []
    for t3 in T3_GRID:
        eps = sq.dispersion([1.0, t2, t3], 256)
        width = eps.max() - eps.min()
        for energy in np.linspace(*np.quantile(eps, [0.02, 0.98]), LIBRARY_ENERGIES):
            entries.append((float(t2), float(t3), float(energy)))
            images.append(target(sq.fermi_surface(energy, FERMI_ETA_FRACTION * width, [1.0, t2, t3])))
    return entries, np.asarray(images, dtype=np.float32)


class MirroredLibrary:
    """square_roundtrip.Library over the mirrored box, with batched matching."""

    def __init__(self, pool):
        from .square_roundtrip import TOP_K
        entries, images = [], []
        for e, i in pool.map(_library_images, T2_GRID):
            entries += e
            images.append(i)
        self.top_k = TOP_K
        self.entries, self.images = entries, np.concatenate(images)
        flat = self.images.reshape(len(self.images), -1).astype(np.float32)
        flat = flat - flat.mean(axis=1, keepdims=True)
        self.flat = flat / np.linalg.norm(flat, axis=1, keepdims=True)

    def match(self, image) -> tuple[int, float]:
        return self.match_many(np.asarray(image)[None])[0]

    def match_many(self, images, chunk: int = 256) -> list[tuple[int, float]]:
        """Among the TOP_K library entries best correlated with each image, the one with the highest
        MaxMetric (square_roundtrip.Library.match)."""
        out = []
        for start in range(0, len(images), chunk):
            block = np.asarray(images[start:start + chunk], dtype=np.float64)
            x = block.reshape(len(block), -1)
            x = (x - x.mean(1, keepdims=True)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            scores = self.flat @ x.T
            for j, image in enumerate(block):
                candidates = np.argpartition(scores[:, j], -self.top_k)[-self.top_k:]
                candidates = candidates[np.argsort(scores[candidates, j])]
                mm = [maxmetric(image, self.images[c].astype(np.float64)) for c in candidates]
                best = int(np.argmax(mm))
                out.append((int(candidates[best]), float(mm[best])))
        return out

    def job(self, m: int, seed: int):
        t2, t3, energy = self.entries[m]
        return [1.0, t2, t3], energy, seed


def _pool(n_workers):
    executor = ProcessPoolExecutor(max_workers=n_workers)

    class Pool:
        @staticmethod
        def map(f, jobs):
            jobs = list(jobs)
            return list(executor.map(f, jobs, chunksize=max(1, len(jobs) // (4 * n_workers))))
    return executor, Pool


def random_cut_reference(run_dir) -> dict:
    """cut_energy.random_cut_test_sets for this run: r between each test QPI and every other map of the
    dataset, overall and in ENERGY_GROUPS groups along the true energy."""
    data = Path(run_dir) / "dataset"
    test = load(data / "test.npz", ("qpi", "energy"))
    pool = np.concatenate([load(data / f"{n}.npz", ("qpi",))["qpi"] for n in ("train", "validation", "test")])
    t, p = normalized_rows(test["qpi"]), normalized_rows(pool)
    r = t @ p.T
    own = np.arange(len(t)) + len(p) - len(t)
    assert np.allclose(r[np.arange(len(t)), own], 1.0)
    others = np.ones(r.shape, dtype=bool)
    others[np.arange(len(t)), own] = False
    p5, p25, p50, p75, p95 = (float(v) for v in np.percentile(r[others], (5, 25, 50, 75, 95)))
    energy = test["energy"]
    groups = np.array_split(np.argsort(energy), ENERGY_GROUPS)
    quartiles = np.array([np.percentile(r[g][others[g]], (25, 50, 75)) for g in groups])
    edges = [float(energy.min())] + [float((energy[a[-1]] + energy[b[0]]) / 2) for a, b in zip(groups[:-1], groups[1:])] \
        + [float(energy.max())]
    return {"n_test": len(t), "n_pool": len(p), "p5": p5, "p25": p25, "median": p50, "p75": p75, "p95": p95,
            "by_energy": {"unit": "t", "edges": edges, "samples_per_group": [int(len(g)) for g in groups],
                          "energy": [float(np.median(energy[g])) for g in groups],
                          "p25": [float(v) for v in quartiles[:, 0]], "median": [float(v) for v in quartiles[:, 1]],
                          "p75": [float(v) for v in quartiles[:, 2]]}}


def roundtrip(run_dir, dim: int, n_workers: int | None = None) -> Path:
    """The paper's square-lattice round trip (square_roundtrip.test_set and test_examples, sigma indices
    0..3) with the mirrored library; the same for the extra sigmas; the library match of every draw
    (benchmark and degeneracy set); and the random-cut reference of the figures."""
    from . import square_roundtrip as srt

    run_dir = Path(run_dir)
    folder = run_dir / f"dcond{dim}" / "benchmark"
    merge_sigma0(folder)
    n_workers = n_workers or workers()
    executor, pool = _pool(n_workers)
    with executor:
        library = MirroredLibrary(pool)
        print(f"library: {len(library.entries)} entries", flush=True)
        result = {"library_size": len(library.entries), "top_k": library.top_k,
                  "test": srt.test_set(run_dir, dim, library, pool)}
        (run_dir / f"dcond{dim}" / "roundtrip.json").write_text(json.dumps(result) + "\n")
        print(srt.test_examples(run_dir, dim, library, pool, 0), flush=True)

        test = srt._load_test(run_dir)
        extra = {}
        for index in range(4, len(SIGMAS)):
            archive, first, order = srt._first_draws(draw_file(folder, index))
            matches = library.match_many(archive["predictions"][[first[i] for i in order]])
            q_pred = pool.map(srt.simulated_qpi, [library.job(m, 7000 + 1000 * index + i)
                                                  for i, (m, _) in zip(order, matches)])
            extra[str(SIGMAS[index])] = {
                "items": order, "maxmetric": [float(archive["maxmetric"][first[i]]) for i in order],
                "lib_mm_pred": [m[1] for m in matches],
                "r_pred": [srt.corr(q, test["qpi"][i]) for q, i in zip(q_pred, order)],
                "r_pred_input": [srt.corr(q, archive["qpis"][first[i]]) for q, i in zip(q_pred, order)]}
            print(f"sigma {SIGMAS[index]:g}: median r_pred {np.median(extra[str(SIGMAS[index])]['r_pred']):.3f}",
                  flush=True)
        (run_dir / f"dcond{dim}" / "roundtrip_extra.json").write_text(json.dumps({"sigmas": extra}) + "\n")

        # library match of every draw: the selected cut and hoppings, and how far the draw is from any model surface
        out = {}
        for index in range(len(SIGMAS)):
            archive = load(draw_file(folder, index), ("predictions",))
            m = library.match_many(archive["predictions"])
            out[f"sigma_{TAGS[index]}_entry"] = np.array([library.entries[k] for k, _ in m])
            out[f"sigma_{TAGS[index]}_lib_mm"] = np.array([v for _, v in m])
        degeneracy = sorted((run_dir / f"dcond{dim}" / "degeneracy").glob("draws_*.npz"))
        if degeneracy:
            predictions = np.concatenate([load(p, ("predictions",))["predictions"] for p in degeneracy])
            m = library.match_many(predictions)
            out["degeneracy_entry"] = np.array([library.entries[k] for k, _ in m])
            out["degeneracy_lib_mm"] = np.array([v for _, v in m])
        np.savez_compressed(run_dir / f"dcond{dim}" / "library_matches.npz", **out)
    write_cut_record(run_dir, dim)
    return run_dir / f"dcond{dim}" / "roundtrip.json"


def write_cut_record(run_dir, dim: int) -> Path:
    """<run>/dcond<dim>/cut_energy.json in the layout of results/paper/cut_energy.json: the selected cut of
    the sigma = 0 round-trip draws against the true energy (cut_energy.test_errors) and the random-cut
    reference, under the run's name."""
    run_dir = Path(run_dir)
    ex = load(run_dir / f"dcond{dim}" / "benchmark" / "roundtrip_examples_sigma_0.npz", ("items", "matched"))
    test = load(run_dir / "dataset" / "test.npz", ("energy", "bandwidth"))
    items = ex["items"]
    raw, modulo = _energy_errors(ex["matched"][:, 2], test["energy"][items], test["bandwidth"][items])
    rng = np.random.default_rng(0)
    other = np.abs(test["energy"][items][rng.permutation(len(items))] - test["energy"][items]) / test["bandwidth"][items]
    record = {"test": {run_dir.name: {"unit": "t", "n": int(len(items)), "median_abs_error_over_W": float(np.median(raw)),
                                      "median_abs_error_over_W_modulo_partner": float(np.median(modulo)),
                                      "median_other_test_sample_over_W": float(np.median(other))}},
              "random_cut_test": {run_dir.name: random_cut_reference(run_dir)}}
    path = run_dir / f"dcond{dim}" / "cut_energy.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    return path


# -------------------------------------------------------------- baselines ----
BASELINE_EPOCHS = 100
BASELINE_BATCH = 16
WIDE_NOISE = (0.0, 2.0)            # wide-noise training: sigma uniform in this range for half the batches


def _networks():
    import torch
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())

    class UNet(nn.Module):                      # QPI -> Fermi surface, pixel-wise MSE
        def __init__(self, c=(32, 64, 128, 256)):
            super().__init__()
            self.down = nn.ModuleList([block(1, c[0]), block(c[0], c[1]), block(c[1], c[2])])
            self.mid = block(c[2], c[3])
            self.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, 2), nn.ConvTranspose2d(c[2], c[1], 2, 2),
                                     nn.ConvTranspose2d(c[1], c[0], 2, 2)])
            self.dec = nn.ModuleList([block(2 * c[2], c[2]), block(2 * c[1], c[1]), block(2 * c[0], c[0])])
            self.out = nn.Conv2d(c[0], 1, 1)

        def forward(self, x):
            skips = []
            for d in self.down:
                x = d(x)
                skips.append(x)
                x = nn.functional.max_pool2d(x, 2)
            x = self.mid(x)
            for u, d, s in zip(self.up, self.dec, reversed(skips)):
                x = d(torch.cat([u(x), s], 1))
            return torch.tanh(self.out(x))

    class EnergyCNN(nn.Module):                 # QPI -> energy of the cut
        def __init__(self, c=(32, 64, 128, 256)):
            super().__init__()
            layers, i = [], 1
            for o in c:
                layers += [block(i, o), nn.MaxPool2d(2)]
                i = o
            self.features = nn.Sequential(*layers)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(c[-1] * 16, 128), nn.SiLU(), nn.Linear(128, 1))

        def forward(self, x):
            return self.head(self.features(x)).squeeze(1)

    return UNet, EnergyCNN


def _train_baseline(kind: str, noise: str, train: dict, validation: dict, device, epochs: int, seed: int = 0):
    import torch
    import torch.nn as nn
    from .data import Augment, perturb_qpi

    torch.manual_seed(seed)
    UNet, EnergyCNN = _networks()
    net = (UNet() if kind == "unet" else EnergyCNN()).to(device)
    e_mu, e_sd = float(train["energy"].mean()), float(train["energy"].std())
    augment = Augment(0.5, (0.35, 0.9), 5, 0.05)
    x_tr = torch.tensor(train["qpi_unit"], dtype=torch.float32)
    y_tr = (torch.tensor(train["target"], dtype=torch.float32)[:, None] if kind == "unet"
            else torch.tensor((train["energy"] - e_mu) / e_sd, dtype=torch.float32))
    x_va = torch.tensor(validation["qpi_unit"], dtype=torch.float32)[:, None].to(device)
    y_va = (torch.tensor(validation["target"], dtype=torch.float32)[:, None] if kind == "unet"
            else torch.tensor((validation["energy"] - e_mu) / e_sd, dtype=torch.float32)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed + 1)
    best, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x_tr), generator=generator).split(BASELINE_BATCH):
            batch = []
            for q in x_tr[idx]:
                q = augment(q[None])[0]
                if noise == "wide" and torch.rand((), generator=generator) < 0.5:
                    q = perturb_qpi(q, float(torch.empty(()).uniform_(*WIDE_NOISE, generator=generator)), generator)
                batch.append(q)
            xb = torch.stack(batch)[:, None].to(device)
            loss = nn.functional.mse_loss(net(xb), y_tr[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(nn.functional.mse_loss(net(x_va), y_va))
        history.append(val)
        if val < best:
            best, best_epoch = val, epoch + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"{kind}/{noise} epoch {epoch + 1}: train {float(loss):.4f} val {val:.4f} best {best:.4f}@{best_epoch}",
                  flush=True)
    net.load_state_dict(best_state)
    net.eval()

    def predict(qpis: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = np.concatenate([net(torch.tensor(qpis[s:s + 256, None], dtype=torch.float32).to(device)).cpu().numpy()
                                  for s in range(0, len(qpis), 256)])
        return out[:, 0] if kind == "unet" else out * e_sd + e_mu
    return predict, {"best_epoch": best_epoch, "best_validation_mse": best, "validation_mse": history,
                     "parameters": int(sum(p.numel() for p in net.parameters()))}, best_state


def baselines(run_dir, dim: int, epochs: int | None = None, n_workers: int | None = None) -> Path:
    """Deterministic and lookup baselines on exactly the inputs the diffusion model was given (the noisy
    benchmark QPIs of every sigma and the degeneracy set), with the energy read out as for the diffusion
    draws (library match)."""
    import torch

    epochs = BASELINE_EPOCHS if epochs is None else epochs
    run_dir = Path(run_dir)
    model_dir = run_dir / f"dcond{dim}"
    out_dir = model_dir / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    parts = {}
    for name in ("train", "validation", "test"):
        d = load(run_dir / "dataset" / f"{name}.npz", ("qpi", "fermi", "energy"))
        parts[name] = {"qpi_unit": unit_qpi(d["qpi"]).astype(np.float32),
                       "target": unit_target(d["fermi"]).astype(np.float32), "energy": d["energy"]}
    inputs = {f"sigma_{TAGS[i]}": benchmark_inputs(model_dir / "benchmark", i) for i in range(len(SIGMAS))}
    degeneracy = sorted((model_dir / "degeneracy").glob("draws_*.npz"))
    if degeneracy:
        d = [load(p, ("qpis", "dataset_indices", "map_index")) for p in degeneracy]
        first = np.unique(np.concatenate([x["map_index"] for x in d]), return_index=True)[1]
        qpis = np.concatenate([x["qpis"] for x in d])[first]
        items = np.concatenate([x["dataset_indices"] for x in d])[first]
        inputs["degeneracy"] = {"qpis": qpis, "dataset_indices": items}
    record, predictions = {}, {}
    for kind in ("unet", "energy"):
        for noise in ("paper", "wide"):
            predict, info, state = _train_baseline(kind, noise, parts["train"], parts["validation"], device, epochs)
            torch.save(state, out_dir / f"{kind}_{noise}.pt")
            record[f"{kind}_{noise}"] = info
            for key, value in inputs.items():
                predictions[f"{kind}_{noise}__{key}"] = predict(value["qpis"]).astype(np.float32)
    # lookup in the training set by QPI correlation: the best entry and the ten best
    train_rows = normalized_rows(parts["train"]["qpi_unit"])
    for key, value in inputs.items():
        r = normalized_rows(value["qpis"]) @ train_rows.T
        top = np.argsort(r, axis=1)[:, ::-1][:, :10]
        predictions[f"lookup__{key}"] = top.astype(np.int64)
        predictions[f"lookup_r__{key}"] = np.take_along_axis(r, top, axis=1).astype(np.float32)
    # library readout of the U-Net predictions, as for the diffusion draws
    executor, pool = _pool(n_workers or workers())
    with executor:
        library = MirroredLibrary(pool)
        for noise in ("paper", "wide"):
            for key in inputs:
                m = library.match_many(predictions[f"unet_{noise}__{key}"])
                predictions[f"unet_{noise}_entry__{key}"] = np.array([library.entries[k] for k, _ in m])
                predictions[f"unet_{noise}_lib_mm__{key}"] = np.array([v for _, v in m])
    for key, value in inputs.items():
        predictions[f"items__{key}"] = value["dataset_indices"]
    np.savez_compressed(out_dir / "predictions.npz", **predictions)
    (out_dir / "training.json").write_text(json.dumps(record, indent=1) + "\n")
    return out_dir / "predictions.npz"


# --------------------------------------------------------------- analysis ----
def _energy_errors(entry_energy, true_energy, width):
    raw = np.abs(entry_energy - true_energy) / width
    modulo = np.minimum(raw, np.abs(entry_energy + true_energy) / width)
    return raw, modulo


def _image_scores(predictions, targets):
    mm_t = np.array([maxmetric(p, t) for p, t in zip(predictions, targets)])
    mm_p = np.array([maxmetric(p, roll(t)) for p, t in zip(predictions, targets)])
    return mm_t, mm_p


def _summary(mm_t=None, mm_p=None, raw=None, modulo=None, lib_mm=None) -> dict:
    out = {}
    if mm_t is not None:
        best = np.maximum(mm_t, mm_p)
        out.update(mm_target_mean=float(mm_t.mean()), mm_partner_mean=float(mm_p.mean()),
                   mm_nearer_mean=float(best.mean()), mm_nearer_median=float(np.median(best)),
                   share_partner_mode=float(np.mean(mm_p > mm_t)))
    if raw is not None:
        out.update(dE_raw_median=float(np.median(raw)), dE_modulo_median=float(np.median(modulo)),
                   share_dE_modulo_below_0p05=float(np.mean(modulo < 0.05)))
    if lib_mm is not None:
        out.update(validity_lib_mm_median=float(np.median(lib_mm)))
    return out


def analysis(run_dir, dim: int) -> Path:
    """Every number of the comparison: per sigma and on the degeneracy set, for the diffusion draws and
    the baselines, MaxMetric to the target, to the mirror partner and to the nearer of the two, the
    energy error raw and modulo the partner (E <-> -E), and how close each output is to some model surface."""
    run_dir = Path(run_dir)
    model_dir = run_dir / f"dcond{dim}"
    test = load(run_dir / "dataset" / "test.npz")
    train = load(run_dir / "dataset" / "train.npz", ("fermi", "energy"))
    target = unit_target(test["fermi"])
    train_target = unit_target(train["fermi"])
    width, energy = test["bandwidth"], test["energy"]
    matches = load(model_dir / "library_matches.npz")
    base = load(model_dir / "baselines" / "predictions.npz") if (model_dir / "baselines" / "predictions.npz").exists() else None
    result = {"sigmas": {}, "degeneracy": {}}
    for index, sigma in enumerate(SIGMAS):
        tag = TAGS[index]
        draws = load(draw_file(model_dir / "benchmark", index))
        items = draws["dataset_indices"]
        raw, mod = _energy_errors(matches[f"sigma_{tag}_entry"][:, 2], energy[items], width[items])
        row = {"diffusion": _summary(draws["maxmetric"], draws["partner_maxmetric"], raw, mod,
                                     matches[f"sigma_{tag}_lib_mm"])}
        if base is not None:
            assert np.array_equal(base[f"items__sigma_{tag}"], items)
            for noise in ("paper", "wide"):
                p = base[f"unet_{noise}__sigma_{tag}"].astype(np.float64)
                mm_t, mm_p = _image_scores(p, target[items])
                raw, mod = _energy_errors(base[f"unet_{noise}_entry__sigma_{tag}"][:, 2], energy[items], width[items])
                row[f"unet_{noise}"] = _summary(mm_t, mm_p, raw, mod, base[f"unet_{noise}_lib_mm__sigma_{tag}"])
                raw, mod = _energy_errors(base[f"energy_{noise}__sigma_{tag}"].astype(np.float64), energy[items],
                                          width[items])
                row[f"cnn_{noise}"] = _summary(raw=raw, modulo=mod)
            top = base[f"lookup__sigma_{tag}"]
            mm_t, mm_p = _image_scores(train_target[top[:, 0]], target[items])
            raw, mod = _energy_errors(train["energy"][top[:, 0]], energy[items], width[items])
            row["lookup"] = _summary(mm_t, mm_p, raw, mod)
        result["sigmas"][str(sigma)] = row
        print(f"sigma {sigma:g}: " + json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in row.items()}),
              flush=True)

    files = sorted((model_dir / "degeneracy").glob("draws_*.npz"))
    if files:
        d = [load(p) for p in files]
        cat = {k: np.concatenate([x[k] for x in d]) for k in ("maxmetric", "partner_maxmetric", "dataset_indices", "map_index")}
        items = cat["dataset_indices"]
        raw, mod = _energy_errors(matches["degeneracy_entry"][:, 2], energy[items], width[items])
        maps = np.unique(cat["map_index"])
        fraction = np.array([np.mean(cat["partner_maxmetric"][cat["map_index"] == m] > cat["maxmetric"][cat["map_index"] == m])
                             for m in maps])
        map_items = np.array([items[cat["map_index"] == m][0] for m in maps])
        zero = test["is_zero"][map_items]
        deg = {"diffusion": {**_summary(cat["maxmetric"], cat["partner_maxmetric"], raw, mod, matches["degeneracy_lib_mm"]),
                             "partner_fraction_per_map": [float(v) for v in fraction],
                             "map_items": [int(v) for v in map_items], "map_is_zero": [bool(v) for v in zero],
                             "share_maps_with_both_modes": float(np.mean((fraction >= 0.1) & (fraction <= 0.9))),
                             "median_partner_fraction": float(np.median(fraction))}}
        if base is not None:
            items_b = base["items__degeneracy"]
            for noise in ("paper", "wide"):
                p = base[f"unet_{noise}__degeneracy"].astype(np.float64)
                mm_t, mm_p = _image_scores(p, target[items_b])
                raw, mod = _energy_errors(base[f"unet_{noise}_entry__degeneracy"][:, 2], energy[items_b], width[items_b])
                deg[f"unet_{noise}"] = _summary(mm_t, mm_p, raw, mod, base[f"unet_{noise}_lib_mm__degeneracy"])
                e = base[f"energy_{noise}__degeneracy"].astype(np.float64)
                raw, mod = _energy_errors(e, energy[items_b], width[items_b])
                deg[f"cnn_{noise}"] = {**_summary(raw=raw, modulo=mod),
                                       "median_abs_predicted_over_abs_true_nonzero":
                                           float(np.median(np.abs(e[~test["is_zero"][items_b]])
                                                           / np.abs(energy[items_b][~test["is_zero"][items_b]])))}
            top = base["lookup__degeneracy"]
            mm_t, mm_p = _image_scores(train_target[top[:, 0]], target[items_b])
            raw, mod = _energy_errors(train["energy"][top[:, 0]], energy[items_b], width[items_b])
            # top-10 lookup: does the list hold both answers?
            both = []
            for row_top, item in zip(top, items_b):
                t_mm = [maxmetric(train_target[j], target[item]) for j in row_top]
                p_mm = [maxmetric(train_target[j], roll(target[item])) for j in row_top]
                modes = {"target" if a > b else "partner" for a, b in zip(t_mm, p_mm)}
                both.append(len(modes) == 2)
            deg["lookup"] = {**_summary(mm_t, mm_p, raw, mod), "top10_share_with_both_modes": float(np.mean(both))}
        result["degeneracy"] = deg
        print("degeneracy: " + json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else "...")
                                                for kk, vv in v.items()} for k, v in deg.items()}), flush=True)
    path = model_dir / "analysis.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    return path
