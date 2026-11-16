"""The 1T-TaSe2 training dataset: disorder-averaged QPI paired with the Fermi surface.

90 Hamiltonians of the 12-shell ensemble (or, with ``model="chiral"``, of the chiral
ensemble, drawn from the same seeds with the same energies and enantiomers) (60 / 15 / 15 for training /
validation / test, disjoint by Hamiltonian), each at eight energies, one per
stratum of the band quantile range [0.04, 0.96], half of them in each CDW
enantiomer. Each QPI map is the mean of |FFT(drho)| over 100 configurations
of 10 point impurities with |V| ~ U(3, 7) meV and random signs. ``ldos`` and
``delta_ldos`` are configuration 0 only.

    python -m fermidiffusion.tase2.dataset --output-dir DIR    # CPU, the achiral 12-shell model
    python -m fermidiffusion.tase2.dataset --model chiral --output-dir results/tase2_chiral/dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..metrics import adjacent_energy_correlation
from ..utils import sha256
from .model import MODELS, band_energy_quantile
from .tmatrix import fermi_canvas, impurity_ldos, qpi_canvas, qpi_lattice

LATTICE_SIZE = 64
N_ENERGIES = 8
QUANTILE_RANGE = (0.04, 0.96)
ETA_LDOS = 1.0                     # meV
ETA_FERMI_RANGE = (0.16, 0.32)     # meV
N_IMPURITIES = 10
IMPURITY_RANGE = (3.0, 7.0)        # meV
N_REALISATIONS = 100
PLAN_SEED = 20260901
SPLITS = {  # Hamiltonian seeds and sample seeds are disjoint between splits
    "train": dict(model_seed_base=1000, n_models=60, sample_seed_base=20260901000000),
    "validation": dict(model_seed_base=5000, n_models=15, sample_seed_base=20260902000000),
    "test": dict(model_seed_base=9000, n_models=15, sample_seed_base=20260903000000),
}


def plan(split: str) -> list[dict]:
    """Per-sample parameters, all drawn from one stream seeded with PLAN_SEED."""
    low, high = QUANTILE_RANGE
    width = (high - low) / N_ENERGIES
    rng = np.random.default_rng(PLAN_SEED)
    records = []
    for name, config in SPLITS.items():  # every split, so each split's draws are fixed
        for model in range(config["n_models"]):
            strata = rng.permutation(N_ENERGIES)
            mirrors = rng.permutation([True] * (N_ENERGIES // 2) + [False] * (N_ENERGIES // 2))
            for index in range(N_ENERGIES):
                quantile = low + (strata[index] + rng.uniform()) * width
                # Two draws reserved for an impurity scale and an LDOS broadening,
                # both now fixed; kept so the published dataset regenerates.
                rng.uniform()
                rng.uniform()
                eta_fermi = rng.uniform(*ETA_FERMI_RANGE)
                if name == split:
                    records.append(dict(
                        model_seed=config["model_seed_base"] + model,
                        sample_seed=config["sample_seed_base"] + model * 100 + index,
                        energy_quantile=float(quantile), eta_fermi=float(eta_fermi),
                        mirror=bool(mirrors[index])))
    return records


def draw_impurities(seed, n_impurities: int = N_IMPURITIES, size: int = LATTICE_SIZE):
    """(flat site, V) at distinct sites, |V| ~ U(IMPURITY_RANGE), random sign."""
    rng = np.random.default_rng(seed)
    sites = rng.choice(size * size, size=n_impurities, replace=False)
    magnitudes = rng.uniform(*IMPURITY_RANGE, size=n_impurities)
    signs = rng.choice([-1.0, 1.0], size=n_impurities)
    return [(int(s), float(m * g)) for s, m, g in zip(sites, magnitudes, signs)]


def simulate(t: dict, energy: float, eta_fermi: float, mirror: bool, sample_seed: int,
             n_realisations: int = N_REALISATIONS) -> dict[str, np.ndarray]:
    """One sample. Configuration k uses the impurities of seed [sample_seed, k]."""
    qpi = np.zeros((64, 64))
    first = None
    for k in range(n_realisations):
        ldos, delta = impurity_ldos(LATTICE_SIZE, energy, ETA_LDOS, draw_impurities([sample_seed, k]), t)
        qpi += qpi_canvas(qpi_lattice(delta), mirror)
        first = (ldos, delta) if first is None else first
    return {"qpi": (qpi / n_realisations).astype(np.float32),
            "fermi": fermi_canvas(energy, eta_fermi, t, mirror),
            "ldos": first[0].astype(np.float32), "delta_ldos": first[1].astype(np.float32)}


def generate(split: str, models: range | None = None, progress: bool = True,
             model: str = "12shell") -> dict[str, np.ndarray]:
    """All samples of a split, or of the Hamiltonians numbered ``models`` within it."""
    records = plan(split)
    if models is not None:
        base = SPLITS[split]["model_seed_base"]
        records = [r for r in records if r["model_seed"] - base in models]
    columns = {key: [] for key in ("qpi", "fermi", "ldos", "delta_ldos", "energy_meV",
                                   "energy_quantile", "band_min_meV", "band_max_meV",
                                   "model_seed", "sample_seed", "eta_fermi_meV", "mirror")}
    current = None
    for count, record in enumerate(records, 1):
        if record["model_seed"] != current:
            current = record["model_seed"]
            t, _ = MODELS[model](current)
        energy, band_min, band_max = band_energy_quantile(t, record["energy_quantile"])
        for key, value in simulate(t, energy, record["eta_fermi"], record["mirror"],
                                   record["sample_seed"]).items():
            columns[key].append(value)
        for key, value in (("energy_meV", energy), ("energy_quantile", record["energy_quantile"]),
                           ("band_min_meV", band_min), ("band_max_meV", band_max),
                           ("eta_fermi_meV", record["eta_fermi"])):
            columns[key].append(np.float32(value))
        for key in ("model_seed", "sample_seed", "mirror"):
            columns[key].append(record[key])
        if progress and count % 40 == 0:
            print(f"  {split}: {count}/{len(records)}", flush=True)
    arrays = {key: np.asarray(value) for key, value in columns.items()}
    n = len(arrays["qpi"])
    arrays.update(eta_ldos_meV=np.full(n, ETA_LDOS, dtype=np.float32),
                  nimp=np.full(n, N_IMPURITIES, dtype=np.int16),
                  n_realisations=np.full(n, N_REALISATIONS, dtype=np.int16),
                  split=np.full(n, split))
    return arrays


def build_dataset(output_dir, model: str = "12shell") -> dict:
    """Writes {train,validation,test}.npz and dataset.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        np.savez_compressed(output_dir / f"{split}.npz", **generate(split, model=model))
    return describe(output_dir, model)


def describe(dataset_dir, model: str = "12shell") -> dict:
    """dataset.json: size, Hamiltonian seeds and SHA256 of each split, basic checks,
    and the QPI correlation between neighbouring energies (training set)."""
    dataset_dir = Path(dataset_dir)
    files, checks, seeds = {}, {}, []
    for split in SPLITS:
        path = dataset_dir / f"{split}.npz"
        with np.load(path, allow_pickle=False) as data:
            qpi, fermi, model_seed, energy = data["qpi"], data["fermi"], data["model_seed"], data["energy_meV"]
        if split == "train":
            adjacent = adjacent_energy_correlation(qpi, model_seed, energy)
        seeds.append(set(int(s) for s in model_seed))
        files[split] = {"samples": len(qpi), "model_seeds": sorted(seeds[-1]), "sha256": sha256(path)}
        checks[f"{split}_finite"] = bool(np.isfinite(qpi).all() and np.isfinite(fermi).all())
        checks[f"{split}_qpis_distinct"] = len({q.tobytes() for q in qpi}) == len(qpi)
    checks["hamiltonians_disjoint"] = all(not (a & b) for i, a in enumerate(seeds) for b in seeds[i + 1:])
    report = {"files": files, "checks": checks, "adjacent_energy_qpi_correlation": adjacent}
    if model != "12shell":
        report = {"model": model, **report}
    (dataset_dir / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(checks.values()):
        raise SystemExit(f"dataset checks failed: {checks}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODELS), default="12shell")
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.output_dir, args.model)["checks"], indent=2))


if __name__ == "__main__":
    main()
