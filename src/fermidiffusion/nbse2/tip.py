"""1H-NbSe2 seen through a tip with k-dependent tunneling (run ``nbse2_tip``).

Physics change of the QPI kernel relative to ``nbse2.qpi``. A Bloch component with in-plane
momentum p decays into vacuum as exp(-kappa(p) z), kappa(p)^2 = kappa0^2 + |p|^2, kappa0 =
0.5123 sqrt(BARRIER_EV - E/2) 1/A (trapezoidal barrier, E the energy of the dI/dV). The tip at
height z above the Nb plane therefore sees the lattice Green's function filtered by
f(p) = exp(-(kappa(p) - kappa0) z) on the legs that reach it:

    drho_tip(r) = -Im sum_ab G_f(r, a) T_ab G_f(b, r) / pi,   G_f(r, a) = sum_p f(p) G0(p) e^{ip(r - a)},

with T unchanged (the impurities sit in the Nb plane). The tip signal is evaluated on a grid twice
as fine as the Nb lattice, so each component k + G decays with its own |k + G| (folded into the
zone of the fine grid, whose inscribed circle |G| holds the whole +/-0.9 |G| window). On the Nb
sites alone the QPI is periodic in q and repeats beyond the first zone at full strength, which a
tip damps. Orbital form factors are left out (point orbitals), so z is an effective height for
every effect that weakens large in-plane momenta. The clean LDOS only reaches q = 0 and the 3 x 3
points, which the model input masks, so it is left out.

Dataset: the ``nbse2`` plan (the same 90 Hamiltonians, splits, energies, CDW, eta and Fermi-
surface targets) with MAPS_PER_SAMPLE QPI maps per (Hamiltonian, energy), each with its own
z ~ U(TIP_HEIGHT_RANGE) and impurity stream sample_seed + COPY_SEED_STEP * copy. z comes from a
stream of its own, so the plan and the targets are those of ``nbse2``. ``test_fixed_z.npz`` holds
the test samples at every z of FIXED_HEIGHTS (copy 0's impurities), for the benchmark by z.

Run ``nbse2_tip4`` (``extra=True``): the same dataset with two more maps per training sample, copy 2
with z ~ U(EXTRA_COPIES[2]) near the sample and copy 3 with z ~ U(EXTRA_COPIES[3]), on impurity streams
of their own. Validation, test and test_fixed_z are those of ``nbse2_tip``, so both runs are scored on
the same maps. In ``nbse2_tip`` the band bottom (six electron pockets along Gamma-M) is read as the band
top (a hole pocket at Gamma) in 5 % of the test maps: through a tip both look like a small ring at low q,
and only 17 band-bottom training maps lie below 1 A.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from ..metrics import adjacent_energy_correlation
from ..tase2.tmatrix import qpi_lattice
from ..utils import sha256
from . import dataset as ds
from .experiment import model_input
from .model import B1, B2, G_BRAGG, Model, mesh, perturbed_hoppings
from .qpi import CELLS, N_IMPURITIES, N_REALISATIONS, canvas_points, draw_impurities, fermi_canvas, supercell_green

TIP_HEIGHT_RANGE = (0.0, 6.0)      # Angstrom above the Nb plane
BARRIER_EV = 4.5
MAPS_PER_SAMPLE = 2
COPY_SEED_STEP = 50                # sample seeds are base + 100 * model + energy index (< 8)
# nbse2_tip4: copy -> (height range in A, impurity seed offset); offsets 25 and 75 stay clear of the other
# samples' seeds (base + 100 * model + index) and of copy 1 (+50)
EXTRA_COPIES = {2: ((0.0, 1.0), 25), 3: ((1.0, 6.0), 75)}
TIP_SEED = 20261125
FIXED_HEIGHTS = (0.0, 2.0, 4.0, 6.0)
FIXED_FILE = "test_fixed_z.npz"


# --------------------------------------------------------------------------- forward model
def kappa0(energy: float) -> float:
    return 0.5123 * np.sqrt(BARRIER_EV - energy / 2)


def tip_filter(z: float, energy: float, cells: int = CELLS) -> np.ndarray:
    """f(p) on the FFT grid of the fine (2 x 3 cells)^2 grid, p folded with 2 b1, 2 b2."""
    k0 = kappa0(energy)
    f = 2 * np.fft.fftfreq(6 * cells)
    f1, f2 = np.meshgrid(f, f, indexing="ij")
    p = f1[..., None] * B1 + f2[..., None] * B2
    p = np.min([np.linalg.norm(p + 2 * (n1 * B1 + n2 * B2), axis=-1) for n1 in (-1, 0, 1) for n2 in (-1, 0, 1)],
               axis=0)
    return np.exp(-(np.sqrt(k0 ** 2 + p ** 2) - k0) * z)


def tip_ldos(g: np.ndarray, impurities, filters) -> list[np.ndarray]:
    """Impurity-induced LDOS at the tip on the fine grid, one map per filter (nbse2.qpi.supercell_ldos
    with the tip legs filtered)."""
    cells = g.shape[0]
    size = 3 * cells
    n = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), -1).reshape(-1, 2)
    offset = (n + 1) % 3 - 1
    cell = ((n - offset) // 3) % cells
    orbital = (offset[:, 0] + 1) * 3 + (offset[:, 1] + 1)
    sites = np.asarray([s for s, _ in impurities], dtype=int)
    strengths = np.asarray([v for _, v in impurities], dtype=float)
    ca, oa = cell[sites], orbital[sites]

    def green(cell_from, orb_from, cell_to, orb_to):
        d = (cell_to - cell_from) % cells
        return g[d[..., 0], d[..., 1], orb_from, orb_to]

    t_matrix = np.linalg.inv(np.diag(1.0 / strengths) - green(ca[:, None], oa[:, None], ca[None, :], oa[None, :]))
    g_ra = green(cell[:, None], orbital[:, None], ca[None, :], oa[None, :]).reshape(size, size, -1)   # G0(r, a)
    g_ar = green(ca[None, :], oa[None, :], cell[:, None], orbital[:, None]).reshape(size, size, -1)   # G0(b, r)
    # G0(p) is periodic in p with b1, b2: the fine grid's momenta take the value at p mod (b1, b2)
    fft_ra = np.tile(np.fft.fft2(g_ra, axes=(0, 1)), (2, 2, 1))
    fft_ar = np.tile(np.fft.fft2(g_ar, axes=(0, 1)), (2, 2, 1))
    out = []
    for f in filters:
        ra = np.fft.ifft2(fft_ra * f[..., None], axes=(0, 1)).reshape((2 * size) ** 2, -1)
        ar = np.fft.ifft2(fft_ar * f[..., None], axes=(0, 1)).reshape((2 * size) ** 2, -1)
        delta = -np.imag(np.einsum("ra,ab,rb->r", ra, t_matrix, ar, optimize=True)) / np.pi
        out.append(delta.reshape(2 * size, 2 * size))
    return out


def fine_canvas(qpi: np.ndarray, extent: float = ds.QPI_EXTENT * G_BRAGG, output_size: int = ds.IMAGE_SIZE,
                orientation_deg: float = ds.ORIENTATION_DEG) -> np.ndarray:
    """nbse2.qpi.qpi_canvas for a QPI on the fine grid (period 2 b1, 2 b2)."""
    fractional = (canvas_points(extent, output_size, orientation_deg) / 2 + 0.5) % 1.0 - 0.5
    size = qpi.shape[0]
    coordinates = np.stack([(fractional[..., 0] + 0.5) * size, (fractional[..., 1] + 0.5) * size])
    return map_coordinates(np.asarray(qpi, dtype=float), coordinates, order=1, mode="wrap")


def simulate_qpi(model: Model, energy: float, seed, heights, eta: float = ds.ETA_LDOS, cells: int = CELLS,
                 n_realisations: int = N_REALISATIONS, n_impurities: int = N_IMPURITIES) -> np.ndarray:
    """Disorder-averaged |FFT| of the tip signal, fftshifted on the fine grid, one per height:
    (len(heights), 6 cells, 6 cells). The impurities are those of nbse2.qpi.simulate_qpi."""
    g = supercell_green(model.hamiltonian(mesh(cells)), energy, eta)
    filters = [tip_filter(z, energy, cells) for z in heights]
    rng = np.random.default_rng(seed)
    total = np.zeros((len(heights), 6 * cells, 6 * cells))
    for _ in range(n_realisations):
        for i, delta in enumerate(tip_ldos(g, draw_impurities(rng, model.bandwidth, n_impurities, 3 * cells), filters)):
            total[i] += qpi_lattice(delta)
    return total / n_realisations


def model_inputs(model: Model, energy: float, seed, heights, n_realisations: int = N_REALISATIONS):
    """(model inputs, unmasked canvases), each (len(heights), 64, 64) float32."""
    full = np.array([fine_canvas(q) for q in simulate_qpi(model, energy, seed, heights,
                                                            n_realisations=n_realisations)])
    return np.array([model_input(f) for f in full]).astype(np.float32), full.astype(np.float32)


# --------------------------------------------------------------------------- dataset
def plan(split: str, extra: bool = False) -> list[dict]:
    """nbse2.dataset.plan with MAPS_PER_SAMPLE copies of every record, each with its own height
    and impurity seed. The height of (sample_seed, copy) comes from its own stream. ``extra``: the
    training split also gets the copies of EXTRA_COPIES (run nbse2_tip4); the first copies are unchanged."""
    copies = {copy: (TIP_HEIGHT_RANGE, COPY_SEED_STEP * copy) for copy in range(MAPS_PER_SAMPLE)}
    if extra and split == "train":
        copies.update(EXTRA_COPIES)
    out = []
    for record in ds.plan(split):
        for copy, (heights, offset) in copies.items():
            z = float(np.random.default_rng([TIP_SEED, record["sample_seed"], copy]).uniform(*heights))
            out.append(dict(record, copy=copy, tip_height_A=z, impurity_seed=record["sample_seed"] + offset))
    return out


def _hamiltonian(job):
    """Rows of one Hamiltonian: (records, fixed). fixed: every record at FIXED_HEIGHTS."""
    records, fixed, n_realisations = job
    t, factors = perturbed_hoppings(records[0]["model_seed"])
    model = Model(t, records[0]["cdw_eV"])
    rows = []
    for record in records:
        energy = model.energy_quantile(record["energy_quantile"])
        eta_fermi = record["eta_fermi_fraction"] * model.bandwidth
        fermi = fermi_canvas(model, energy, eta_fermi, ds.FERMI_EXTENT * G_BRAGG, ds.IMAGE_SIZE,
                             ds.ORIENTATION_DEG).astype(np.float32)
        heights = FIXED_HEIGHTS if fixed else (record["tip_height_A"],)
        qpi, full = model_inputs(model, energy, record["impurity_seed"], heights, n_realisations)
        for z, q, f in zip(heights, qpi, full):
            rows.append(dict(qpi=q, qpi_full=f, fermi=fermi, energy_eV=energy, energy_quantile=record["energy_quantile"],
                             cdw_eV=record["cdw_eV"], bandwidth_eV=model.bandwidth, eta_fermi_eV=eta_fermi,
                             shell_factors=factors.astype(np.float32), model_seed=record["model_seed"],
                             sample_seed=record["sample_seed"], impurity_seed=record["impurity_seed"],
                             copy=record["copy"], tip_height_A=z))
    return rows


def generate(split: str, fixed: bool = False, models=None, workers: int | None = None,
             n_realisations: int = N_REALISATIONS, extra: bool = False) -> dict[str, np.ndarray]:
    """All maps of a split (fixed: the split's copy-0 records at every height of FIXED_HEIGHTS),
    or those of the Hamiltonians numbered ``models`` within it."""
    records = [r for r in plan(split, extra) if not fixed or r["copy"] == 0]
    if models is not None:
        base = ds.SPLITS[split]["model_seed_base"]
        records = [r for r in records if r["model_seed"] - base in models]
    groups = {}
    for r in records:
        groups.setdefault(r["model_seed"], []).append(r)
    jobs = [(group, fixed, n_realisations) for group in groups.values()]
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = [row for result in executor.map(_hamiltonian, jobs) for row in result]
    print(f"  {split}{' fixed z' if fixed else ''}: {len(rows)} maps", flush=True)
    arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    for key in ("energy_eV", "energy_quantile", "cdw_eV", "bandwidth_eV", "eta_fermi_eV", "tip_height_A"):
        arrays[key] = arrays[key].astype(np.float32)
    n = len(rows)
    arrays.update(eta_ldos_eV=np.full(n, ds.ETA_LDOS, dtype=np.float32), nimp=np.full(n, N_IMPURITIES, dtype=np.int16),
                  n_realisations=np.full(n, n_realisations, dtype=np.int16), split=np.full(n, split))
    return arrays


def build_dataset(output_dir, workers: int | None = None, extra: bool = False) -> dict:
    """Writes {train,validation,test}.npz, test_fixed_z.npz and dataset.json (extra: run nbse2_tip4)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ds.SPLITS:
        np.savez_compressed(output_dir / f"{split}.npz", **generate(split, workers=workers, extra=extra))
    np.savez_compressed(output_dir / FIXED_FILE, **generate("test", fixed=True, workers=workers))
    return describe(output_dir, extra)


def _corr(a, b) -> float:
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def describe(dataset_dir, extra: bool = False) -> dict:
    """dataset.json: settings, sizes, seeds and SHA256, the checks of nbse2.dataset.describe (the
    adjacent-energy correlation on copy 0, one map per energy), the correlation between the two
    copies of a sample, and the heights drawn."""
    dataset_dir = Path(dataset_dir)
    files, checks, seeds = {}, {}, []
    for split in (*ds.SPLITS, "test_fixed_z"):
        path = dataset_dir / (FIXED_FILE if split == "test_fixed_z" else f"{split}.npz")
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in ("qpi", "fermi", "model_seed", "energy_eV", "copy", "tip_height_A",
                                           "sample_seed")}
        if split == "train":
            first = arrays["copy"] == 0
            adjacent = adjacent_energy_correlation(arrays["qpi"][first], arrays["model_seed"][first],
                                                   arrays["energy_eV"][first])
            by_sample = {}
            for q, s in zip(arrays["qpi"], arrays["sample_seed"]):
                by_sample.setdefault(int(s), []).append(q)
            copies = float(np.median([_corr(*v[:2]) for v in by_sample.values() if len(v) >= 2]))   # copies 0 and 1
            heights = arrays["tip_height_A"]
        if split != "test_fixed_z":
            seeds.append(set(int(s) for s in arrays["model_seed"]))
        files[split] = {"samples": len(arrays["qpi"]), "model_seeds": sorted(set(int(s) for s in arrays["model_seed"])),
                        "sha256": sha256(path)}
        checks[f"{split}_finite"] = bool(np.isfinite(arrays["qpi"]).all() and np.isfinite(arrays["fermi"]).all())
        checks[f"{split}_fermi_positive"] = bool((arrays["fermi"] > 0).all())
        checks[f"{split}_qpis_distinct"] = len({q.tobytes() for q in arrays["qpi"]}) == len(arrays["qpi"])
    checks["hamiltonians_disjoint"] = all(not (a & b) for i, a in enumerate(seeds) for b in seeds[i + 1:])
    checks["adjacent_energy_qpi_correlation_below_0_4"] = bool(adjacent < ds.MAX_ADJACENT_CORRELATION)
    settings = dict(base="nbse2.dataset", tip_height_range_A=TIP_HEIGHT_RANGE, barrier_eV=BARRIER_EV,
                    maps_per_sample=MAPS_PER_SAMPLE, copy_seed_step=COPY_SEED_STEP, tip_seed=TIP_SEED,
                    extra_train_copies={str(k): {"tip_height_range_A": v[0], "impurity_seed_offset": v[1]}
                                        for k, v in EXTRA_COPIES.items()} if extra else {},
                    fixed_heights_A=FIXED_HEIGHTS, fine_grid_factor=2, image_size=ds.IMAGE_SIZE,
                    qpi_extent_G=ds.QPI_EXTENT, fermi_extent_G=ds.FERMI_EXTENT, n_energies=ds.N_ENERGIES,
                    eta_ldos_eV=ds.ETA_LDOS, cells=CELLS, n_impurities=N_IMPURITIES, n_realisations=N_REALISATIONS,
                    plan_seed=ds.PLAN_SEED)
    report = {"settings": settings, "files": files, "checks": checks, "adjacent_energy_qpi_correlation": adjacent,
              "median_qpi_correlation_between_copies": copies,
              "train_tip_height_A": {"min": float(heights.min()), "median": float(np.median(heights)),
                                     "max": float(heights.max())}}
    (dataset_dir / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(checks.values()):
        raise SystemExit(f"dataset checks failed: {checks}")
    return report


# --------------------------------------------------------------------------- benchmark by height
Z_SEED = 20261126


def fixed_height_file(output_dir, index: int) -> Path:
    return Path(output_dir) / f"maxmetric_z_{FIXED_HEIGHTS[index]:g}A.npz"


def sample_fixed_height(config: dict, weights, fixed_path, index: int, output_dir) -> Path:
    """One draw per test sample at tip height FIXED_HEIGHTS[index], sigma = 0. Test sample k uses the
    noise of seed Z_SEED + k at every height, so the heights are compared draw by draw. ``weights``
    may be another run's (the nbse2 model on the same inputs)."""
    import torch

    from .. import benchmark
    from ..data import load_split, prepare_target, to_unit_range
    from ..metrics import maxmetric
    from ..model import SeededNoise, load_trained

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_split(fixed_path)
    rows = np.flatnonzero(np.isclose(data["tip_height_A"], FIXED_HEIGHTS[index]))
    targets = np.stack([prepare_target(torch.from_numpy(data["fermi"][i].astype(np.float32))).numpy() for i in rows])
    qpis = np.stack([to_unit_range(torch.from_numpy(data["qpi"][i].astype(np.float32))).numpy() for i in rows])
    seeds = Z_SEED + np.arange(len(rows))
    ddpm, noise_model, encoder = load_trained(config, weights, device)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(rows), benchmark.BATCH_SIZE):
            stop = min(start + benchmark.BATCH_SIZE, len(rows))
            context = encoder(torch.from_numpy(qpis[start:stop, None].astype(np.float32)).to(device))
            out = ddpm.sample(noise_model, context, config["sampling"]["guidance_scale"],
                              SeededNoise(seeds[start:stop], ddpm.num_timesteps))
            predictions.append(out[:, 0].cpu().numpy().astype(np.float32))
            print(f"z = {FIXED_HEIGHTS[index]:g} A: {stop}/{len(rows)}", flush=True)
    predictions = np.concatenate(predictions)
    path = fixed_height_file(output_dir, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, targets=targets.astype(np.float32), qpis=qpis.astype(np.float32),
                        dataset_indices=rows, seeds=seeds, tip_height_A=np.asarray(FIXED_HEIGHTS[index]),
                        weights=np.asarray(str(weights)),
                        maxmetric=np.asarray([maxmetric(p, t) for p, t in zip(predictions, targets)]))
    return path


# --------------------------------------------------------------------------- round trip
_AXIS = np.linspace(-1.0, 1.0, ds.IMAGE_SIZE)
_RING = np.round(np.hypot(*np.meshgrid(_AXIS, _AXIS, indexing="ij")) / (_AXIS[1] - _AXIS[0])).astype(int)


def angular(image: np.ndarray) -> np.ndarray:
    """The band pixels of a map minus its radial profile (means over rings one pixel wide), 0 elsewhere."""
    from .roundtrip import BAND
    x = np.asarray(image, dtype=float)
    profile = np.bincount(_RING[BAND], x[BAND]) / np.maximum(np.bincount(_RING[BAND]), 1)
    return np.where(BAND, x - profile[np.minimum(_RING, len(profile) - 1)], 0.0)


def corr_angular(a, b) -> float:
    """Round-trip r on the angular part only: the tip gives every map a similar radial envelope, which
    raises the plain r of unrelated maps (results/nbse2_tip/controls/chance_measured.json)."""
    from .roundtrip import corr
    return corr(angular(a), angular(b))


ROUNDTRIP_HEIGHTS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)   # candidates for the one height of a measured grid


def simulated_qpi(job) -> np.ndarray:
    """Model inputs (len(heights), 64, 64) of library entry (seed, cdw, energy) with impurity stream
    ``sample_seed``, as nbse2.roundtrip.simulated_qpi but through the tip."""
    from .roundtrip import model as cached_model
    seed, cdw, energy, sample_seed, heights = job
    return model_inputs(cached_model(seed, cdw), energy, sample_seed, heights)[0]


def _test_set(run_dir: Path, dim: int, library, pool) -> dict:
    from ..benchmark import SIGMAS, draw_file
    from .roundtrip import corr, target

    with np.load(run_dir / "dataset" / "test.npz", allow_pickle=False) as data:
        test = {k: data[k] for k in ("qpi", "fermi", "model_seed", "cdw_eV", "energy_eV", "tip_height_A",
                                     "sample_seed")}
    n = len(test["qpi"])
    z = test["tip_height_A"].astype(float)
    target_match = [library.match(target(f)) for f in test["fermi"]]
    q_target = pool.map(simulated_qpi, [(*library.entries[m], 8000 + i, (z[i],)) for i, (m, _) in enumerate(target_match)])
    q_true = pool.map(simulated_qpi, [(int(test["model_seed"][i]), float(test["cdw_eV"][i]), float(test["energy_eV"][i]),
                                       9000 + i, (z[i],)) for i in range(n)])
    same = test["sample_seed"][:, None] == test["sample_seed"][None, :]     # the other copy of a sample is left out
    out = {"tip_height_A": z.tolist(),
           "r_target": [corr(q[0], test["qpi"][i]) for i, q in enumerate(q_target)],
           "r_true": [corr(q[0], test["qpi"][i]) for i, q in enumerate(q_true)],
           "r_other": [float(np.mean([corr(test["qpi"][j], test["qpi"][i]) for j in range(n) if not same[i, j]]))
                       for i in range(n)],
           "r_true_angular": [corr_angular(q[0], test["qpi"][i]) for i, q in enumerate(q_true)],
           "r_other_angular": [float(np.mean([corr_angular(test["qpi"][j], test["qpi"][i]) for j in range(n)
                                              if not same[i, j]])) for i in range(n)],
           "lib_mm_target": [m[1] for m in target_match], "sigmas": {}}
    for index, sigma in enumerate(SIGMAS):
        with np.load(draw_file(run_dir / f"dcond{dim}" / "benchmark", index), allow_pickle=False) as data:
            predictions, qpis, items, mm = data["predictions"], data["qpis"], data["dataset_indices"], data["maxmetric"]
        first = {}
        for k, i in enumerate(items):
            first.setdefault(int(i), k)
        order = sorted(first)
        matches = [library.match(predictions[first[i]]) for i in order]
        q_pred = pool.map(simulated_qpi, [(*library.entries[m], 7000 + 1000 * index + i, (z[i],))
                                          for i, (m, _) in zip(order, matches)])
        out["sigmas"][str(sigma)] = {
            "items": order, "maxmetric": [float(mm[first[i]]) for i in order], "lib_mm_pred": [m[1] for m in matches],
            "matched_energy_eV": [float(library.entries[m][2]) for m, _ in matches],
            "r_pred": [corr(q[0], test["qpi"][i]) for q, i in zip(q_pred, order)],
            "r_pred_angular": [corr_angular(q[0], test["qpi"][i]) for q, i in zip(q_pred, order)],
            "r_pred_input": [corr(q[0], qpis[first[i]]) for q, i in zip(q_pred, order)]}
        print(f"sigma {sigma:g}: median r_pred {np.median(out['sigmas'][str(sigma)]['r_pred']):.3f}", flush=True)
    return out


def experiment_roundtrip(posterior_path, library, pool, draws: int = 10, heights=ROUNDTRIP_HEIGHTS) -> dict:
    """Round trip of the first ``draws`` draws of every measured map at every candidate height. The
    height of the grid is the one with the highest median r over all maps and draws (one height for
    the whole grid: the tip is held at each pixel's setpoint height for every bias); ``r`` is at that height."""
    from .roundtrip import corr

    with np.load(posterior_path, allow_pickle=False) as data:
        samples, map_index, qpi, bias = data["samples"], data["map_index"], data["qpi"], data["bias_mV"]
    rows = []
    for i in range(len(qpi)):
        chosen = np.flatnonzero(map_index == i)[:draws]
        matches = [library.match(samples[k]) for k in chosen]
        q = pool.map(simulated_qpi, [(*library.entries[m], 6000 + int(k), tuple(heights))
                                     for k, (m, _) in zip(chosen, matches)])
        rows.append({"bias_mV": float(bias[i]), "draws": chosen.tolist(),
                     "r_by_height": [[corr(s[h], qpi[i]) for s in q] for h in range(len(heights))],
                     "r_angular_by_height": [[corr_angular(s[h], qpi[i]) for s in q] for h in range(len(heights))],
                     "lib_mm": [m[1] for m in matches],
                     "matched_energy_eV": [float(library.entries[m][2]) for m, _ in matches],
                     "matched_cdw_eV": [float(library.entries[m][1]) for m, _ in matches]})
    median = [float(np.median([r for row in rows for r in row["r_by_height"][h]])) for h in range(len(heights))]
    best = int(np.argmax(median))
    for row in rows:
        row["r"] = row["r_by_height"][best]
        row["r_angular"] = row["r_angular_by_height"][best]
        print(f"{row['bias_mV']:.0f} mV: mean r {np.mean(row['r']):.3f} (z = {heights[best]:g} A)", flush=True)
    angular_median = [float(np.median([r for row in rows for r in row["r_angular_by_height"][h]]))
                      for h in range(len(heights))]
    return {"heights_A": list(heights), "median_r_by_height": median, "median_r_angular_by_height": angular_median,
            "tip_height_A": heights[best], "rows": rows}


def roundtrip(run_dir, dim: int, workers: int | None = None) -> Path:
    """dcond<dim>/roundtrip.json as nbse2.roundtrip.run, with every re-simulated QPI through the tip:
    a test map at its own height, the measured grid at the one height of experiment_roundtrip."""
    from .roundtrip import Library, _with_pool

    run_dir = Path(run_dir)

    def task(pool):
        library = Library(pool)
        out = {"library_size": len(library.entries), "test": _test_set(run_dir, dim, library, pool), "experiment": {}}
        path = run_dir / f"dcond{dim}" / "experiment" / "c6sym" / "posterior.npz"
        if path.exists():
            out["experiment"]["c6sym_heights"] = experiment_roundtrip(path, library, pool)
            out["experiment"]["c6sym"] = out["experiment"]["c6sym_heights"]["rows"]
        return out

    result = _with_pool(workers, task)
    path = run_dir / f"dcond{dim}" / "roundtrip.json"
    path.write_text(json.dumps(result) + "\n")
    return path


def test_examples(run_dir, dim: int, library, pool, sigma_index: int = 0) -> Path:
    """nbse2.roundtrip.test_examples through the tip (each test map at its own height); same draws and
    impurity streams as roundtrip.json, so r reproduces r_pred."""
    from ..benchmark import SIGMAS, TAGS, draw_file
    from .roundtrip import corr

    run_dir = Path(run_dir)
    with np.load(run_dir / "dataset" / "test.npz", allow_pickle=False) as data:
        qpi, z = data["qpi"], data["tip_height_A"].astype(float)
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
    q_pred = [q[0] for q in pool.map(simulated_qpi, [(*e, 7000 + 1000 * sigma_index + i, (z[i],))
                                                     for i, e in zip(order, entries)])]
    path = folder / f"roundtrip_examples_sigma_{TAGS[sigma_index]}.npz"
    np.savez_compressed(path, items=np.asarray(order), draw=np.asarray(draws), sigma=SIGMAS[sigma_index],
                        r=np.array([corr(q, qpi[i]) for q, i in zip(q_pred, order)]), tip_height_A=z[order],
                        maxmetric=archive["maxmetric"][draws], lib_mm=np.array([m[1] for m in matches]),
                        matched_seed=np.array([e[0] for e in entries]), matched_cdw_eV=np.array([e[1] for e in entries]),
                        matched_energy_eV=np.array([e[2] for e in entries]),
                        qpi=qpi[order].astype(np.float32), input_qpi=archive["qpis"][draws],
                        simulated_qpi=np.asarray(q_pred, dtype=np.float32),
                        target=archive["targets"][draws], prediction=archive["predictions"][draws])
    return path


def experiment_examples(run_dir, dim: int, roundtrip_file: str = "roundtrip.json",
                        posterior: Path | None = None, output: Path | None = None) -> Path:
    """nbse2.roundtrip.experiment_examples through the tip, at the grid height of ``roundtrip_file``:
    for every measured map the draw with the median round-trip r, re-simulated with its impurity stream."""
    from .roundtrip import corr, library_hamiltonians

    run_dir = Path(run_dir)
    record = json.loads((run_dir / f"dcond{dim}" / roundtrip_file).read_text())
    record = record["experiment"]["c6sym_heights"] if "experiment" in record else record
    z = record["tip_height_A"]
    seeds = {cdw: seed for seed, cdw in library_hamiltonians()}
    posterior = posterior or run_dir / f"dcond{dim}" / "experiment" / "c6sym" / "posterior.npz"
    with np.load(posterior, allow_pickle=False) as data:
        samples, map_index, qpi = data["samples"], data["map_index"], data["qpi"]
    out = {key: [] for key in ("map_index", "bias_mV", "draw", "r", "r_all", "seed", "cdw_eV", "energy_eV",
                               "simulated_qpi", "sample", "measured_qpi", "posterior_mean", "posterior_std")}
    for i, row in enumerate(record["rows"]):
        j = int(np.argsort(row["r"])[len(row["r"]) // 2])
        k, cdw, energy = int(row["draws"][j]), row["matched_cdw_eV"][j], row["matched_energy_eV"][j]
        simulated = simulated_qpi((seeds[cdw], cdw, energy, 6000 + k, (z,)))[0]
        draws = samples[map_index == i]
        for key, value in (("map_index", i), ("bias_mV", row["bias_mV"]), ("draw", k), ("r", corr(simulated, qpi[i])),
                           ("r_all", row["r"]), ("seed", seeds[cdw]), ("cdw_eV", cdw), ("energy_eV", energy),
                           ("simulated_qpi", simulated), ("sample", samples[k]), ("measured_qpi", qpi[i]),
                           ("posterior_mean", draws.mean(axis=0)), ("posterior_std", draws.std(axis=0))):
            out[key].append(value)
    path = output or posterior.parent / "roundtrip_examples.npz"
    np.savez_compressed(path, tip_height_A=np.asarray(z), **{key: np.asarray(value) for key, value in out.items()})
    return path


def main() -> None:
    import argparse

    from .roundtrip import Library, _with_pool

    parser = argparse.ArgumentParser(description="nbse2_tip round trip (python -m fermidiffusion.nbse2.tip)")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--test-examples", action="store_true", help="dcond<dim>/benchmark/roundtrip_examples_sigma_0.npz")
    parser.add_argument("--examples", action="store_true", help="dcond<dim>/experiment/c6sym/roundtrip_examples.npz")
    args = parser.parse_args()
    if args.test_examples:
        print(_with_pool(args.workers, lambda pool: test_examples(args.run_dir, args.dim, Library(pool), pool)))
    if args.examples:
        print(experiment_examples(args.run_dir, args.dim))
    if not (args.test_examples or args.examples):
        print(roundtrip(args.run_dir, args.dim, args.workers))


if __name__ == "__main__":
    main()
