"""Square-lattice benchmark: model, exact T-matrix QPI and the training dataset.

The dispersion is

    eps(k) = 2 t1 (cos kx + cos ky) + 4 t2 cos kx cos ky + 2 t3 (cos 2kx + cos 2ky),

Eq. (cuprate) of the paper with the opposite overall sign, which maps E -> -E
and gives the same set of contours. t1 = 1 sets the energy unit, so all
energies here are in units of t1, and mu = 0 (shifting mu is the same as
shifting E).

The impurity problem is solved exactly on a periodic N x N lattice:

    G0(R)   = (1/N^2) sum_k exp(i k.R) / (E + i eta - eps(k))
    T       = [diag(1/V) - G0(Ra - Rb)]^-1
    drho(r) = -Im[sum_ab G0(r - Ra) T_ab G0(Rb - r)] / pi

Build the dataset (CPU):

    python -m fermidiffusion.square_lattice --output-dir results/square_lattice/dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

from .metrics import adjacent_energy_correlation, maxmetric_sets, top_set
from .utils import sha256

SIZE = 64
SEED = 20260915

# Hamiltonians and energies
N_HAMILTONIANS = 180
T2_RANGE = (0.0, 0.8)
T3_RANGE = (0.0, 0.6)
N_ENERGIES = 4                   # per Hamiltonian
QUANTILE_RANGE = (0.04, 0.96)    # energies are spread evenly between these band quantiles
BAND_MESH = 256                  # k-mesh for bandwidth and band quantiles

# Forward simulation
ETA_FRACTION = 0.07                      # LDOS broadening, fraction of the bandwidth W
ETA_FERMI_FRACTION = (0.0114, 0.0229)    # Fermi-surface broadening, fraction of W
N_IMPURITIES = 10
IMPURITY_WIDTH = 2.0                     # V ~ N(0, IMPURITY_WIDTH^2)
N_REALISATIONS = 100

# Splits (in Hamiltonians) and dataset gates
N_VALIDATION = N_TEST = 30
MAX_ADJACENT_CORRELATION = 0.40
MIN_COVERAGE = 0.80
COVERAGE_SAMPLES = 40


# ---------------------------------------------------------------- physics ----
def dispersion(hoppings, size: int) -> np.ndarray:
    """eps(k) on the size x size mesh k = 2 pi (i, j) / size; hoppings = (t1, t2, t3)."""
    t1, t2, t3 = (float(t) for t in hoppings)
    frac = np.arange(size) / size
    kx, ky = 2 * np.pi * frac[:, None], 2 * np.pi * frac[None, :]
    return (2 * t1 * (np.cos(kx) + np.cos(ky))
            + 4 * t2 * np.cos(kx) * np.cos(ky)
            + 2 * t3 * (np.cos(2 * kx) + np.cos(2 * ky)))


def fermi_surface(energy: float, eta: float, hoppings, size: int = SIZE) -> np.ndarray:
    """Lorentzian-broadened spectral function A(k, E), centred on k = 0."""
    eps = dispersion(hoppings, size)
    return np.fft.fftshift((eta / np.pi) / ((energy - eps) ** 2 + eta ** 2))


def impurity_ldos(energy: float, eta: float, hoppings, impurities, size: int = SIZE) -> np.ndarray:
    """Impurity-induced LDOS on the periodic lattice; impurities = [((ix, iy), V), ...]."""
    sites = np.array([site for site, _ in impurities], dtype=int)
    strengths = np.array([float(v) for _, v in impurities], dtype=float)
    if np.any(np.abs(strengths) < 1e-12):
        raise ValueError("impurity strengths must be non-zero")
    g_r = np.fft.ifft2(1.0 / (complex(energy, eta) - dispersion(hoppings, size)))
    grid = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1)
    delta_ab = sites[:, None, :] - sites[None, :, :]
    t_matrix = np.linalg.inv(np.diag(1.0 / strengths)
                             - g_r[delta_ab[..., 0] % size, delta_ab[..., 1] % size])
    r_minus_a = grid[:, :, None, :] - sites[None, None, :, :]
    g_ra = g_r[r_minus_a[..., 0] % size, r_minus_a[..., 1] % size]
    g_ar = g_r[(-r_minus_a[..., 0]) % size, (-r_minus_a[..., 1]) % size]
    delta_g = np.einsum("xya,ab,xyb->xy", g_ra, t_matrix, g_ar, optimize=True)
    return -np.imag(delta_g) / np.pi


def qpi(ldos: np.ndarray) -> np.ndarray:
    """|FFT| of the LDOS with its mean removed, centred on q = 0."""
    values = np.asarray(ldos, dtype=float)
    return np.abs(np.fft.fftshift(np.fft.fft2(values - values.mean())))


def draw_impurities(rng, count: int, width: float, size: int = SIZE):
    """Distinct random sites with V ~ N(0, width^2)."""
    flat = rng.choice(size * size, size=count, replace=False)
    return [((int(s) // size, int(s) % size), float(v))
            for s, v in zip(flat, rng.standard_normal(count) * width)]


# ---------------------------------------------------------------- dataset ----
def sample_hamiltonians(n: int = N_HAMILTONIANS, seed: int = SEED) -> dict[str, np.ndarray]:
    """(t2, t3) uniform in their ranges and N_ENERGIES energies per Hamiltonian.

    The energies are evenly spaced between the band quantiles in QUANTILE_RANGE,
    shifted together by a random fraction of the spacing. Placing them at band
    quantiles instead would bunch them near the van Hove energy.
    """
    rng = np.random.default_rng(seed)
    rows = {"hamiltonian_id": [], "hoppings": [], "energy": []}
    seen = set()
    for identifier in range(n):
        while True:
            t2, t3 = float(rng.uniform(*T2_RANGE)), float(rng.uniform(*T3_RANGE))
            if (round(t2, 6), round(t3, 6)) not in seen:
                seen.add((round(t2, 6), round(t3, 6)))
                break
        hoppings = [1.0, t2, t3]
        lo, hi = np.quantile(dispersion(hoppings, BAND_MESH), QUANTILE_RANGE)
        step = (hi - lo) / N_ENERGIES
        for energy in lo + (np.arange(N_ENERGIES) + rng.uniform(0.0, 1.0)) * step:
            rows["hamiltonian_id"].append(identifier)
            rows["hoppings"].append(hoppings)
            rows["energy"].append(float(energy))
    return {"hamiltonian_id": np.asarray(rows["hamiltonian_id"], dtype=np.int64),
            "hoppings": np.asarray(rows["hoppings"], dtype=float),
            "energy": np.asarray(rows["energy"], dtype=float)}


def simulate(systems: dict, seed: int = SEED, n_realisations: int = N_REALISATIONS,
             n_impurities: int = N_IMPURITIES, progress: bool = True) -> dict[str, np.ndarray]:
    """QPI (mean of |FFT drho| over impurity configurations) and Fermi surface per row.

    ``ldos`` is realisation 0 only: averaging a real-space LDOS over impurity
    positions would just restore the clean, uniform LDOS.
    """
    keys = ("qpi", "fermi", "ldos", "eta_ldos", "eta_fermi", "bandwidth")
    out = {key: [] for key in keys}
    for i, (energy, hoppings) in enumerate(zip(systems["energy"], systems["hoppings"])):
        eps = dispersion(hoppings, BAND_MESH)
        width = float(eps.max() - eps.min())
        eta = ETA_FRACTION * width
        rng = np.random.default_rng([seed, i])
        eta_fermi = float(rng.uniform(*ETA_FERMI_FRACTION)) * width
        total, first = np.zeros((SIZE, SIZE)), None
        for _ in range(n_realisations):
            rho = impurity_ldos(energy, eta, hoppings, draw_impurities(rng, n_impurities, IMPURITY_WIDTH))
            total += qpi(rho)
            first = rho if first is None else first
        for key, value in zip(keys, (total / n_realisations, fermi_surface(energy, eta_fermi, hoppings),
                                     first, eta, eta_fermi, width)):
            out[key].append(value)
        if progress and ((i + 1) % 40 == 0 or i + 1 == len(systems["energy"])):
            print(f"  simulated {i + 1}/{len(systems['energy'])}", flush=True)
    arrays = {key: np.asarray(value) for key, value in out.items()}
    count = len(arrays["qpi"])
    arrays.update({key: np.asarray(systems[key][:count]) for key in ("hamiltonian_id", "hoppings", "energy")})
    arrays.update(sample_seed=np.arange(count), nimp=np.full(count, n_impurities),
                  n_realisations=np.full(count, n_realisations),
                  impurity_width=np.full(count, IMPURITY_WIDTH))
    return arrays


def split_by_hamiltonian(points: np.ndarray, seed: int = SEED, n_validation: int = N_VALIDATION,
                         n_test: int = N_TEST) -> dict[str, np.ndarray]:
    """Hamiltonian indices per split, with every held-out Hamiltonian strictly
    inside the convex hull of the training ones in (t2, t3)."""
    rng = np.random.default_rng(seed)
    hull = set(ConvexHull(points).vertices.tolist())
    interior = np.array([i for i in range(len(points)) if i not in hull])
    for _ in range(200):
        shuffled = rng.permutation(interior)
        held = {"validation": shuffled[:n_validation],
                "test": shuffled[n_validation:n_validation + n_test]}
        held_all = set(np.concatenate(list(held.values())).tolist())
        train = np.array([i for i in range(len(points)) if i not in held_all])
        if np.all(Delaunay(points[train]).find_simplex(points[np.concatenate(list(held.values()))]) >= 0):
            return {"train": train, **held}
    raise RuntimeError("could not find a split with all held-out Hamiltonians interior")


def quality_checks(train: dict, test: dict, seed: int = SEED) -> dict:
    """The two gates a dataset had to pass before training.

    1. Neighbouring energies of one Hamiltonian must give distinguishable QPI
       maps (mean correlation at most MAX_ADJACENT_CORRELATION); otherwise the
       best the model can do is the average Fermi surface of the Hamiltonian.
    2. Every test Fermi surface must resemble some training one (mean best
       MaxMetric over COVERAGE_SAMPLES test samples at least MIN_COVERAGE).
       This gate looks at the test set, so the test set informed the dataset
       design, though not the choice of model or checkpoint.
    """
    adjacent = adjacent_energy_correlation(train["qpi"], train["hamiltonian_id"], train["energy"])
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(test["fermi"]), min(COVERAGE_SAMPLES, len(test["fermi"])), replace=False)
    train_sets = [top_set(np.log(f.astype(float))) for f in train["fermi"]]
    coverage = float(np.mean([max(maxmetric_sets(t, top_set(np.log(test["fermi"][i].astype(float))))
                                  for t in train_sets) for i in probe]))
    return {"adjacent_energy_qpi_correlation": {"value": adjacent, "max": MAX_ADJACENT_CORRELATION,
                                                "pass": adjacent <= MAX_ADJACENT_CORRELATION},
            "test_coverage_by_training_fermi_surfaces": {"value": coverage, "min": MIN_COVERAGE,
                                                         "pass": coverage >= MIN_COVERAGE}}


def build_dataset(output_dir) -> dict:
    """Sample, simulate and split; writes {train,validation,test}.npz and dataset.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = simulate(sample_hamiltonians())
    ids = np.unique(arrays["hamiltonian_id"])
    points = np.array([arrays["hoppings"][arrays["hamiltonian_id"] == k][0, 1:3] for k in ids])
    metadata = json.dumps({"units": "energies in units of t1", "size": SIZE,
                           "eta_fraction": ETA_FRACTION, "eta_fermi_fraction": ETA_FERMI_FRACTION,
                           "n_impurities": N_IMPURITIES, "impurity_width": IMPURITY_WIDTH,
                           "n_realisations": N_REALISATIONS, "seed": SEED})
    for name, index in split_by_hamiltonian(points).items():
        rows = np.flatnonzero(np.isin(arrays["hamiltonian_id"], ids[index]))
        np.savez_compressed(output_dir / f"{name}.npz", **{key: value[rows] for key, value in arrays.items()},
                            split=np.full(len(rows), name), metadata_json=np.asarray(metadata))
    return describe(output_dir)


def describe(dataset_dir) -> dict:
    """dataset.json: size, Hamiltonians and SHA256 of each split, and the quality gates."""
    dataset_dir = Path(dataset_dir)
    parts, files = {}, {}
    for name in ("train", "validation", "test"):
        path = dataset_dir / f"{name}.npz"
        with np.load(path, allow_pickle=False) as data:
            parts[name] = {key: data[key] for key in ("qpi", "fermi", "energy", "hamiltonian_id")}
        files[name] = {"samples": len(parts[name]["qpi"]),
                       "hamiltonians": sorted(int(k) for k in np.unique(parts[name]["hamiltonian_id"])),
                       "sha256": sha256(path)}
    report = {"files": files, "gates": quality_checks(parts["train"], parts["test"])}
    (dataset_dir / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(gate["pass"] for gate in report["gates"].values()):
        raise SystemExit(f"dataset failed its quality gates: {report['gates']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.output_dir)["gates"], indent=2))


if __name__ == "__main__":
    main()
