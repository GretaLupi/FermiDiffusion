"""Paths and helpers shared by the appendix analyses."""

from pathlib import Path

import numpy as np

from fermidiffusion.metrics import maxmetric  # noqa: F401  (re-exported for the scripts)
from fermidiffusion.square_lattice import dispersion

REPO = Path(__file__).resolve().parents[2]
RUNS = {"square": REPO / "results" / "square_lattice", "nbse2": REPO / "results" / "nbse2",
        "tase2_chiral": REPO / "results" / "tase2_chiral"}
OUTPUT = REPO / "results" / "paper"
FIGURES = REPO / "figures" / "appendix"
TITLES = {"square": "Square lattice", "nbse2": r"NbSe$_2$", "tase2_chiral": r"TaSe$_2$"}
SIGMA_TAGS = ("0", "0p05", "0p1", "5")


def split(system: str, name: str) -> dict:
    with np.load(RUNS[system] / "dataset" / f"{name}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def draws(system: str, dim: int = 64, tag: str = "0") -> dict:
    with np.load(RUNS[system] / f"dcond{dim}" / "benchmark" / f"maxmetric_sigma_{tag}.npz") as data:
        return {key: data[key] for key in data.files}


def targets(fermi: np.ndarray) -> np.ndarray:
    """Log-scaled Fermi surfaces in [-1, 1], in float64. The appendix scores
    against these; the benchmark files hold the float32 versions the network saw."""
    images = np.log(np.asarray(fermi, dtype=np.float64))
    flat = images.reshape(len(images), -1)
    lo, hi = flat.min(axis=1)[:, None, None], flat.max(axis=1)[:, None, None]
    return 2.0 * (images - lo) / (hi - lo) - 1.0


def item_means(archive: dict) -> np.ndarray:
    """Mean MaxMetric over the draws of each test sample."""
    ids, values = archive["dataset_indices"], archive["maxmetric"]
    return np.array([values[ids == i].mean() for i in np.unique(ids)])


def band_quantile(system: str, test: dict) -> np.ndarray:
    if "energy_quantile" in test:
        return np.asarray(test["energy_quantile"], dtype=float)
    return np.array([np.mean(dispersion(h, 64) < e) for h, e in zip(test["hoppings"], test["energy"])])
