"""MaxMetric: geometric overlap of the brightest pixels of two images.

MM = 1 / (1 + d_sym), where d_sym is the mean nearest-neighbour distance, in
pixels, between the top-``top_percent`` pixel sets of the two images, taken
symmetrically. MM = 1 is an exact match.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

TOP_PERCENT = 7.5


def top_set(image: np.ndarray, top_percent: float = TOP_PERCENT) -> np.ndarray:
    """Pixel coordinates at or above the (100 - top_percent) percentile."""
    image = np.asarray(image).squeeze()
    return np.argwhere(image >= np.quantile(image, 1.0 - top_percent / 100.0))


def maxmetric_sets(a: np.ndarray, b: np.ndarray) -> float:
    d_ab = cKDTree(b).query(a, k=1)[0]
    d_ba = cKDTree(a).query(b, k=1)[0]
    return float(1.0 / (1.0 + (d_ab.sum() + d_ba.sum()) / (len(d_ab) + len(d_ba))))


def maxmetric(prediction: np.ndarray, target: np.ndarray,
              top_percent: float = TOP_PERCENT) -> float:
    return maxmetric_sets(top_set(prediction, top_percent), top_set(target, top_percent))


def adjacent_energy_correlation(qpi: np.ndarray, groups: np.ndarray, energies: np.ndarray) -> float:
    """Mean Pearson correlation between the QPI maps of neighbouring energies of
    one Hamiltonian. Near 1, the QPI cannot tell the energies apart."""
    values = []
    for key in np.unique(groups):
        rows = np.flatnonzero(groups == key)
        flat = qpi[rows[np.argsort(energies[rows])]].reshape(len(rows), -1).astype(np.float64)
        z = (flat - flat.mean(1, keepdims=True)) / np.maximum(flat.std(1, keepdims=True), 1e-30)
        values.append(np.diag(z @ z.T / z.shape[1], 1))
    return float(np.concatenate(values).mean())
