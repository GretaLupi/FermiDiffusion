"""Geometry of the sqrt13 x sqrt13 star-of-David superlattice of 1T-TaSe2.

One site per star of David on a triangular lattice with a = sqrt13 a_Ta =
12.65 Angstrom, rotated by +13.9 degrees from the Ta lattice. Lengths in
Angstrom, wave vectors in 1/Angstrom.
"""

from __future__ import annotations

import numpy as np

A_ATOM = 3.50985                                   # Ta-Ta spacing
M_SQRT13 = np.array([[4, 1], [-1, 3]], dtype=int)  # superlattice in units of the Ta lattice

_a1 = np.array([A_ATOM, 0.0])
_a2 = np.array([-A_ATOM / 2, A_ATOM * np.sqrt(3) / 2])
A1 = M_SQRT13[0, 0] * _a1 + M_SQRT13[0, 1] * _a2
A2 = M_SQRT13[1, 0] * _a1 + M_SQRT13[1, 1] * _a2
B1, B2 = 2 * np.pi * np.linalg.inv(np.array([A1, A2])).T

# The six shortest reciprocal vectors, which bound the Brillouin zone.
G_SHELL = np.array([B1, -B1, B2, -B2, B1 - B2, B2 - B1])


def k_grid(size: int) -> np.ndarray:
    """The size x size periodic k-mesh f1 B1 + f2 B2, f = 0, 1/size, ..., shape (size, size, 2)."""
    frac = np.arange(size, dtype=float) / size
    f1, f2 = np.meshgrid(frac, frac, indexing="ij")
    return f1[..., None] * B1 + f2[..., None] * B2


def in_bz(kx, ky) -> np.ndarray:
    """True inside the first Brillouin zone."""
    k = np.stack([kx, ky], axis=-1)
    inside = np.ones(np.shape(kx), dtype=bool)
    for g in G_SHELL:
        inside &= (k @ g) <= (g @ g) / 2 + 1e-9
    return inside


def bz_hexagon() -> np.ndarray:
    """The six zone corners, closed, for plotting."""
    corner = (B1 + B2) / 3
    angles = np.arange(6) * np.pi / 3
    corners = np.stack([np.cos(angles) * corner[0] - np.sin(angles) * corner[1],
                        np.sin(angles) * corner[0] + np.cos(angles) * corner[1]], axis=1)
    return np.vstack([corners, corners[:1]])
