"""Paths and helpers shared by the appendix analyses."""

from pathlib import Path

import numpy as np

from fermidiffusion.metrics import maxmetric  # noqa: F401  (re-exported for the scripts)
from fermidiffusion.square_lattice import dispersion

REPO = Path(__file__).resolve().parents[2]
# The runs of the paper. "nbse2" is the paper's NbSe2 run, the model trained on the QPI seen through the tip
# (results/nbse2_tip), so that every script that reads NbSe2 results through RUNS["nbse2"] reads that run.
RUNS = {"square_mirrored": REPO / "results" / "square_mirrored", "nbse2": REPO / "results" / "nbse2_tip",
        "nbse2_tip": REPO / "results" / "nbse2_tip", "tase2_chiral": REPO / "results" / "tase2_chiral"}
# Families where every QPI map has two valid Fermi surfaces: the target and the target shifted by (pi, pi),
# which is the Fermi surface of the mirror partner (-t', -t'', -E). Predictions are scored against the nearer one.
DEGENERATE = ("square_mirrored",)
OUTPUT = REPO / "results" / "paper"
FIGURES = REPO / "figures" / "appendix"
TITLES = {"square_mirrored": "Square lattice", "nbse2": r"NbSe$_2$", "nbse2_tip": r"NbSe$_2$", "tase2_chiral": r"TaSe$_2$"}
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


def partner(image: np.ndarray) -> np.ndarray:
    """The other valid answer of a degenerate family: the image shifted by (pi, pi)."""
    return np.roll(image, (image.shape[-2] // 2, image.shape[-1] // 2), axis=(-2, -1))


def score(system: str, prediction: np.ndarray, target: np.ndarray) -> float:
    """MaxMetric of a prediction, for a degenerate family against the nearer of its two valid answers."""
    value = maxmetric(prediction, target)
    return max(value, maxmetric(prediction, partner(target))) if system in DEGENERATE else value


def nearer_maxmetric(system: str, archive: dict) -> np.ndarray:
    """MaxMetric of stored draws (benchmark files), against the nearer valid answer for a degenerate family."""
    values = np.asarray(archive["maxmetric"], dtype=float)
    return np.maximum(values, archive["partner_maxmetric"]) if system in DEGENERATE else values
