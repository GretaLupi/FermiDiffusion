"""Measured 1H-NbSe2 QPI: model inputs, and the band-structure comparison with simulations.

Model input (``model_input``), for simulated and measured maps alike: every
pixel outside the ``band`` mask (|q| < 0.1 |G|, |q| > 0.9 |G| and discs of
CDW_MASK around the 3x3 superlattice points, Bragg peaks included) is set to
the median of the band pixels, so the CDW peaks, which are 5x (measured) to
40x (simulated) brighter than the band QPI, no longer set the [-1, 1] scale.

Measured inputs: the grid cleaned by ``fermidiffusion.grids`` and put on the
dataset frame (+/-QPI_EXTENT |G|, 64 x 64, a Bragg peak along +q_x), in two
branches as for TaSe2: ``raw`` (hexagon-corrected) and ``c6sym`` (also
C6-symmetrized). Each input averages BIAS_AVERAGE neighbouring biases (30 mV;
the simulations broaden by eta = 20 meV, 40 meV FWHM, and keep r = 0.999
with their own 3-energy average) in non-overlapping windows, and is smoothed by
MEASURED_SMOOTHING px over the band pixels (the top of the training blur range;
the measured |FFT| has no structure finer than ~1.5 px). Two maps 10 mV apart
correlate at r = 0.20 (c6sym) against 0.98 in the simulations: the difference
is noise, which this removes. Each input is scaled to [-1, 1]; ``bias_mV`` is the
window centre, and a map at bias V corresponds to E = eV + delta, delta the
doping shift from the HOPG.

    python -m fermidiffusion.nbse2.experiment --output inputs.npz

Comparison, on dataset-frame images (measured inputs or simulated QPI alike):

* ``window``: Pearson r over WINDOW = 0.1 < |q|/|G| < 0.9 (no q = 0, no Bragg peaks).
* ``band``: the same with discs of CDW_MASK = 0.06 |G| around every 3x3
  superlattice point removed from both maps, smoothed over the rest only.
  At 0.03-0.04 |G| the peak tails still set the score; from 0.06 on it does not
  depend on the radius.
* ``dispersive``: band maps minus each set's energy average, so only what
  changes with energy is compared. Its ceiling is the same score between
  measured maps 20 mV apart (``noise_ceiling``): 0.08 for this grid, which the
  simulations reach (2026-10-14), so it cannot rank models here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ..experiment import scale_map
from ..grids import Grid
from .dataset import IMAGE_SIZE, QPI_EXTENT

WINDOW = (0.1, 0.9)          # |q|/|G|
CDW_MASK = 0.06              # |q|/|G|
BAND_SMOOTHING = 1.0         # pixels
BIAS_AVERAGE = 3             # neighbouring biases per measured input
MEASURED_SMOOTHING = 0.9     # pixels


def model_input(image: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    """The map with every pixel outside ``band`` set to the band median, optionally
    smoothed over the band pixels only (so no peak leaks in); not yet scaled."""
    _, band = masks(image.shape[-1])
    image = np.asarray(image, dtype=np.float64)
    if smoothing:
        w = band.astype(float)
        image = gaussian_filter(np.where(band, image, 0.0), smoothing) / np.maximum(gaussian_filter(w, smoothing), 1e-9)
    return np.where(band, image, np.median(image[band])).astype(np.float32)


def prepare_inputs(output, grid: Grid | None = None) -> None:
    """inputs.npz: bias_mV (window centres, increasing), bias_window_mV, scan, and raw
    and c6sym, each (n_windows, 64, 64) in [-1, 1]. Biases beyond the last full
    window are left out."""
    grid = Grid.load("nbse2") if grid is None else grid
    order = np.argsort(grid.bias)
    order = order[:len(order) // BIAS_AVERAGE * BIAS_AVERAGE].reshape(-1, BIAS_AVERAGE)
    branches = {"raw": [], "c6sym": []}
    for window in order:
        for branch, symmetrize in (("raw", False), ("c6sym", True)):
            frames = [grid.frame(*grid.qpi(k, symmetrize=symmetrize), QPI_EXTENT, IMAGE_SIZE) for k in window]
            branches[branch].append(scale_map(model_input(np.mean(frames, axis=0), MEASURED_SMOOTHING)))
    bias = 1e3 * grid.bias[order]
    np.savez_compressed(output, bias_mV=bias.mean(axis=1), bias_window_mV=bias,
                        scan=np.full(len(order), grid.path.name),
                        **{b: np.stack(v).astype(np.float32) for b, v in branches.items()})


def masks(size: int = IMAGE_SIZE, extent: float = QPI_EXTENT, cdw_mask: float = CDW_MASK):
    """(window, band) boolean masks on the dataset frame."""
    axis = np.linspace(-extent, extent, size)
    QX, QY = np.meshgrid(axis, axis, indexing="ij")
    window = (np.hypot(QX, QY) > WINDOW[0]) & (np.hypot(QX, QY) < WINDOW[1])
    b1, b2 = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3) / 2])
    band = window.copy()
    for m1 in range(-3, 4):
        for m2 in range(-3, 4):
            p = (m1 * b1 + m2 * b2) / 3
            band &= np.hypot(QX - p[0], QY - p[1]) > cdw_mask
    return window, band


def band_map(image: np.ndarray, band: np.ndarray, sigma: float = BAND_SMOOTHING) -> np.ndarray:
    """image over its median on ``band``, smoothed over band pixels only, the median elsewhere."""
    image = image / np.median(image[band])
    if sigma:
        w = band.astype(float)
        image = gaussian_filter(image * w, sigma) / np.maximum(gaussian_filter(w, sigma), 1e-9)
    return np.where(band, image, np.median(image[band]))


def correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def scores(measured: np.ndarray, simulated: np.ndarray) -> dict[str, np.ndarray]:
    """Per-energy window, band and dispersive r between two stacks (n, size, size) at the same energies."""
    window, band = masks(measured.shape[-1])
    mb = np.array([band_map(m, band) for m in measured])
    sb = np.array([band_map(s, band) for s in simulated])
    md, sd = mb - mb.mean(0), sb - sb.mean(0)
    return {"window": np.array([correlation(m, s, window) for m, s in zip(measured, simulated)]),
            "band": np.array([correlation(m, s, band) for m, s in zip(mb, sb)]),
            "dispersive": np.array([correlation(m, s, band) for m, s in zip(md, sd)])}


def noise_ceiling(measured: np.ndarray, step: int = 1) -> float:
    """Median dispersive r between measured maps ``step`` energies apart."""
    _, band = masks(measured.shape[-1])
    mb = np.array([band_map(m, band) for m in measured])
    md = mb - mb.mean(0)
    return float(np.median([correlation(a, b, band) for a, b in zip(md[:-step], md[step:])]))


def nearest_samples(measured: np.ndarray, qpi: np.ndarray, count: int = 5, mask: str = "band"):
    """For each measured map, the indices and r of the ``count`` most similar dataset QPI maps."""
    window, band = masks(measured.shape[-1])
    m = band if mask == "band" else window
    prepared = np.array([band_map(x, band) for x in qpi]) if mask == "band" else qpi
    flat = prepared[:, m]
    flat = (flat - flat.mean(1, keepdims=True)) / flat.std(1, keepdims=True)
    out = []
    for image in measured:
        x = band_map(image, band)[m] if mask == "band" else image[m]
        r = flat @ ((x - x.mean()) / x.std()) / m.sum()
        best = np.argsort(r)[::-1][:count]
        out.append((best, r[best]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", default="nbse2", help="the measured grid in grids.GRIDS (default: nbse2)")
    args = parser.parse_args()
    prepare_inputs(args.output, Grid.load(args.grid))


if __name__ == "__main__":
    main()
