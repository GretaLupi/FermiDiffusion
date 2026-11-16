"""The 1H-NbSe2 training dataset: disorder-averaged QPI paired with the unfolded Fermi surface.

90 Hamiltonians (60 / 15 / 15 for training / validation / test, disjoint by
Hamiltonian), each with pyqula's five hopping shells perturbed as for TaSe2
(``model.perturbed_hoppings``) and its own 3x3 CDW, peak to peak ~ U(CDW_RANGE).
Each is sampled at eight energies, one per stratum of the band quantile range
[0.04, 0.96] of the CDW spectrum. Each QPI map is the mean |FFT| of the total
LDOS over 100 configurations of 10 point impurities (``qpi``), on a 90 x 90 Nb
lattice with eta = ETA_LDOS. ``fermi`` is the unfolded A(k, E) with eta_fermi
~ U(0.0114, 0.0229) W, as for the square lattice and TaSe2.

Both images are 64 x 64 cartesian windows with a Bragg peak along +q_x: the QPI
spans +/-QPI_EXTENT |G|, the Fermi surface +/-FERMI_EXTENT |G| (the first zone,
whose corners sit at 0.577 |G|). ``qpi`` is the model input, with the CDW and
Bragg peaks and |q| outside 0.1-0.9 |G| set to the band median
(``experiment.model_input``): unmasked, the CDW peaks are up to 40x the band
QPI and make maps of one Hamiltonian correlate at r = 0.96 across energies
(0.30 masked). ``qpi_full`` keeps the unmasked map. Energies are stored from the half-filling level; a measured
map at bias V corresponds to E = eV + delta for a doping shift delta, which the
band-quantile sampling covers without a separate parameter.

    python -m fermidiffusion.nbse2.dataset --output-dir results/nbse2/dataset    # CPU, ~15 min
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..metrics import adjacent_energy_correlation
from ..utils import sha256
from .model import G_BRAGG, Model, perturbed_hoppings
from .qpi import CELLS, N_IMPURITIES, N_REALISATIONS, fermi_canvas, qpi_canvas, simulate_qpi

IMAGE_SIZE = 64
QPI_EXTENT = 0.9                   # |G|
FERMI_EXTENT = 0.6                 # |G|
ORIENTATION_DEG = -30.0            # b1, the Bragg peak at 30 deg in pyqula's frame, along +q_x
N_ENERGIES = 8
QUANTILE_RANGE = (0.04, 0.96)
CDW_RANGE = (0.0, 0.2)             # eV, peak to peak
ETA_LDOS = 0.02                    # eV
ETA_FERMI_FRACTION = (0.0114, 0.0229)   # of W
PLAN_SEED = 20261014
MAX_ADJACENT_CORRELATION = 0.4
SPLITS = {  # Hamiltonian seeds and sample seeds are disjoint between splits
    "train": dict(model_seed_base=1000, n_models=60, sample_seed_base=20261014000000),
    "validation": dict(model_seed_base=5000, n_models=15, sample_seed_base=20261015000000),
    "test": dict(model_seed_base=9000, n_models=15, sample_seed_base=20261016000000),
}


def plan(split: str) -> list[dict]:
    """Per-sample parameters, all drawn from one stream seeded with PLAN_SEED."""
    low, high = QUANTILE_RANGE
    width = (high - low) / N_ENERGIES
    rng = np.random.default_rng(PLAN_SEED)
    records = []
    for name, config in SPLITS.items():  # every split, so each split's draws are fixed
        for model in range(config["n_models"]):
            cdw = rng.uniform(*CDW_RANGE)
            strata = rng.permutation(N_ENERGIES)
            for index in range(N_ENERGIES):
                quantile = low + (strata[index] + rng.uniform()) * width
                eta_fermi = rng.uniform(*ETA_FERMI_FRACTION)
                if name == split:
                    records.append(dict(
                        model_seed=config["model_seed_base"] + model,
                        sample_seed=config["sample_seed_base"] + model * 100 + index,
                        cdw_eV=float(cdw), energy_quantile=float(quantile),
                        eta_fermi_fraction=float(eta_fermi)))
    return records


def simulate(model: Model, energy: float, eta_fermi: float, sample_seed: int,
             n_realisations: int = N_REALISATIONS) -> dict[str, np.ndarray]:
    """One sample; the impurities of configuration k come from the stream of ``sample_seed``.
    ``qpi`` is the model input (``experiment.model_input``), ``qpi_full`` the unmasked map."""
    from .experiment import model_input   # experiment imports this module

    qpi, ldos, delta = simulate_qpi(model, energy, ETA_LDOS, sample_seed, CELLS, n_realisations)
    full = qpi_canvas(qpi, QPI_EXTENT * G_BRAGG, IMAGE_SIZE, ORIENTATION_DEG).astype(np.float32)
    return {"qpi": model_input(full), "qpi_full": full,
            "fermi": fermi_canvas(model, energy, eta_fermi, FERMI_EXTENT * G_BRAGG, IMAGE_SIZE,
                                  ORIENTATION_DEG).astype(np.float32),
            "ldos": ldos.astype(np.float32), "delta_ldos": delta.astype(np.float32)}


def generate(split: str, models: range | None = None, progress: bool = True,
             n_realisations: int = N_REALISATIONS) -> dict[str, np.ndarray]:
    """All samples of a split, or of the Hamiltonians numbered ``models`` within it."""
    records = plan(split)
    if models is not None:
        base = SPLITS[split]["model_seed_base"]
        records = [r for r in records if r["model_seed"] - base in models]
    columns = {key: [] for key in ("qpi", "qpi_full", "fermi", "ldos", "delta_ldos", "energy_eV", "energy_quantile",
                                   "cdw_eV", "bandwidth_eV", "eta_fermi_eV", "shell_factors",
                                   "model_seed", "sample_seed")}
    current = None
    for count, record in enumerate(records, 1):
        if record["model_seed"] != current:
            current = record["model_seed"]
            t, factors = perturbed_hoppings(current)
            model = Model(t, record["cdw_eV"])
        energy = model.energy_quantile(record["energy_quantile"])
        eta_fermi = record["eta_fermi_fraction"] * model.bandwidth
        sample = simulate(model, energy, eta_fermi, record["sample_seed"], n_realisations)
        for key, value in sample.items():
            columns[key].append(value)
        for key, value in (("energy_eV", energy), ("energy_quantile", record["energy_quantile"]),
                           ("cdw_eV", record["cdw_eV"]), ("bandwidth_eV", model.bandwidth),
                           ("eta_fermi_eV", eta_fermi)):
            columns[key].append(np.float32(value))
        columns["shell_factors"].append(factors.astype(np.float32))
        for key in ("model_seed", "sample_seed"):
            columns[key].append(record[key])
        if progress and count % 40 == 0:
            print(f"  {split}: {count}/{len(records)}", flush=True)
    arrays = {key: np.asarray(value) for key, value in columns.items()}
    n = len(arrays["qpi"])
    arrays.update(eta_ldos_eV=np.full(n, ETA_LDOS, dtype=np.float32),
                  nimp=np.full(n, N_IMPURITIES, dtype=np.int16),
                  n_realisations=np.full(n, n_realisations, dtype=np.int16),
                  split=np.full(n, split))
    return arrays


def build_dataset(output_dir) -> dict:
    """Writes {train,validation,test}.npz and dataset.json."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        np.savez_compressed(output_dir / f"{split}.npz", **generate(split))
    return describe(output_dir)


def describe(dataset_dir) -> dict:
    """dataset.json: settings, size, Hamiltonian seeds and SHA256 of each split, basic
    checks, and the QPI correlation between neighbouring energies (training set)."""
    dataset_dir = Path(dataset_dir)
    files, checks, seeds = {}, {}, []
    for split in SPLITS:
        path = dataset_dir / f"{split}.npz"
        with np.load(path, allow_pickle=False) as data:
            qpi, fermi, model_seed, energy = data["qpi"], data["fermi"], data["model_seed"], data["energy_eV"]
        if split == "train":
            adjacent = adjacent_energy_correlation(qpi, model_seed, energy)
        seeds.append(set(int(s) for s in model_seed))
        files[split] = {"samples": len(qpi), "model_seeds": sorted(seeds[-1]), "sha256": sha256(path)}
        checks[f"{split}_finite"] = bool(np.isfinite(qpi).all() and np.isfinite(fermi).all())
        checks[f"{split}_fermi_positive"] = bool((fermi > 0).all())
        checks[f"{split}_qpis_distinct"] = len({q.tobytes() for q in qpi}) == len(qpi)
    checks["hamiltonians_disjoint"] = all(not (a & b) for i, a in enumerate(seeds) for b in seeds[i + 1:])
    # BSCCO lesson: above ~0.4 the QPI cannot tell a Hamiltonian's energies apart
    checks["adjacent_energy_qpi_correlation_below_0_4"] = bool(adjacent < MAX_ADJACENT_CORRELATION)
    settings = dict(image_size=IMAGE_SIZE, qpi_extent_G=QPI_EXTENT, fermi_extent_G=FERMI_EXTENT,
                    orientation_deg=ORIENTATION_DEG, n_energies=N_ENERGIES, quantile_range=QUANTILE_RANGE,
                    cdw_range_eV=CDW_RANGE, eta_ldos_eV=ETA_LDOS, eta_fermi_fraction=ETA_FERMI_FRACTION,
                    cells=CELLS, n_impurities=N_IMPURITIES, n_realisations=N_REALISATIONS,
                    plan_seed=PLAN_SEED)
    report = {"settings": settings, "files": files, "checks": checks,
              "adjacent_energy_qpi_correlation": adjacent}
    (dataset_dir / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(checks.values()):
        raise SystemExit(f"dataset checks failed: {checks}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.output_dir)["checks"], indent=2))


if __name__ == "__main__":
    main()
