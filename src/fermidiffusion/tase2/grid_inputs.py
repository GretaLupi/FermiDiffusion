"""Model inputs for the TaSe2 model from measured 1T-TaSe2 grids (Createc, via grids.py).

Per grid in ``grids.GRIDS`` (crop, defects, line offsets and plane, Hann window, |FFT|, q = 0
mask, hexagon correction on the six sqrt13 CDW peaks, optional C6 symmetrization), then:

1. Frame: the window of the TaSe2 training canvas, +/-0.36 1/A with the measured |Q_CDW|
   scaled to the model's 0.573 1/A (EXTENT = 0.628 |Q_CDW|), a CDW peak along the first
   axis as in ``tase2.tmatrix`` (where the training canvas puts it).
2. Average of BIAS_AVERAGE neighbouring biases, in non-overlapping windows (9 mV).
3. The centre, r < CENTRE_FILL of the half-width (0.094 |Q_CDW|), set to the median of the
   rest: it holds the masked q = 0 peak and a non-dispersing small-q excess that the training
   maps do not have (their intensity is flat across the window).
4. Gaussian smoothing of SMOOTHING px (the top of the training blur), scaling to [-1, 1].

No CDW masking: the published TaSe2 model was trained without it, and the CDW peaks lie
outside the window (its corners reach 0.89 |Q_CDW|).

    python -m fermidiffusion.tase2.grid_inputs --grid 1ttase2_monolayer --output inputs.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ..experiment import scale_map
from ..grids import GRIDS, Grid
from .lattice import B1
from .tmatrix import IMAGE_SIZE, Q_EXTENT

EXTENT = Q_EXTENT / float(np.linalg.norm(B1))      # half-width in units of |Q_CDW|
BIAS_AVERAGE = 3
CENTRE_FILL = 0.15                                 # fraction of the half-width
SMOOTHING = 0.9                                    # px


def centre_fill(frame: np.ndarray, radius: float = CENTRE_FILL) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, frame.shape[0])
    r = np.hypot(*np.meshgrid(axis, axis, indexing="ij"))
    return np.where(r < radius, np.median(frame[r >= radius]), frame)


def model_input(frames: np.ndarray) -> np.ndarray:
    """Steps 2-4 for the frames of one bias window, (k, n, n) -> (n, n) in [-1, 1]."""
    return scale_map(gaussian_filter(centre_fill(np.mean(frames, axis=0)), SMOOTHING))


def prepare_inputs(name: str, output, normalize: bool = False, stride: int = 1) -> None:
    """inputs.npz: bias_mV (window centres, increasing), bias_window_mV, scan, raw and c6sym,
    each (n_windows, 64, 64) in [-1, 1], every ``stride``-th window. Biases beyond the last
    full window are left out."""
    grid = Grid(**{**GRIDS[name], "normalize": normalize})
    order = np.argsort(grid.bias)
    order = order[:len(order) // BIAS_AVERAGE * BIAS_AVERAGE].reshape(-1, BIAS_AVERAGE)[::stride]
    branches = {"raw": [], "c6sym": []}
    for window in order:
        for branch, symmetrize in (("raw", False), ("c6sym", True)):
            frames = [grid.frame(*grid.qpi(k, symmetrize=symmetrize), EXTENT, IMAGE_SIZE) for k in window]
            branches[branch].append(model_input(np.array(frames)))
    bias = 1e3 * grid.bias[order]
    np.savez_compressed(output, bias_mV=bias.mean(axis=1), bias_window_mV=bias, scan=np.full(len(order), name),
                        normalize=np.asarray(normalize),
                        **{b: np.stack(v).astype(np.float32) for b, v in branches.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", choices=[k for k in GRIDS if k.startswith("1ttase2")], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--stride", type=int, default=1, help="keep every n-th bias window")
    args = parser.parse_args()
    prepare_inputs(args.grid, args.output, args.normalize, args.stride)


if __name__ == "__main__":
    main()
