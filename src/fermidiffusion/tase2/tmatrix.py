"""Exact T-matrix LDOS and QPI for point impurities in the TaSe2 model.

On a periodic Ns x Ns star-of-David lattice (sites ordered row-major in
(n1, n2)):

    G0(R)   = ifft2[1 / (E + i eta - eps(k))]
    T       = [diag(1/V) - G0(Ra - Rb)]^-1
    drho(r) = -Im[sum_ab G0(r - Ra) T_ab G0(Rb - r)] / pi

QPI and Fermi surfaces are interpolated onto a 64 x 64 cartesian window of
+/-0.36 1/Angstrom, which leaves out the CDW Bragg peaks at 0.573 1/Angstrom.
The window is rotated by 16.1 degrees so the star-of-David peaks line up with
the axes of the experimental FFTs; ``mirror`` gives the other CDW enantiomer.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .lattice import B1, B2, k_grid
from .model import eps, hoppings

IMAGE_SIZE = 64
Q_EXTENT = 0.36                    # 1/Angstrom
ORIENTATION_DEG = 16.102113751986


def clean_green(size: int, energy: float, eta: float, t: dict | None = None,
                dispersion: np.ndarray | None = None) -> np.ndarray:
    """G0(R, E) on the periodic size x size lattice.

    ``dispersion`` replaces the TaSe2 band with any single band eps(k) given on
    the size x size mesh f1 b1 + f2 b2 (f = 0, 1/size, ...) of another lattice.
    """
    if dispersion is None:
        dispersion = eps(k_grid(size), hoppings() if t is None else t)
    if dispersion.shape != (size, size):
        raise ValueError(f"dispersion has shape {dispersion.shape}, expected {(size, size)}")
    return np.fft.ifft2(1.0 / (complex(energy, eta) - dispersion))


def impurity_ldos(size: int, energy: float, eta: float, impurities, t: dict | None = None,
                  dispersion: np.ndarray | None = None):
    """(total LDOS, impurity-induced LDOS), each (size, size).

    ``impurities`` holds (flat site index, V) pairs at distinct sites;
    ``dispersion`` as in ``clean_green``.
    """
    sites = np.asarray([site for site, _ in impurities], dtype=int)
    strengths = np.asarray([v for _, v in impurities], dtype=float)
    if len(np.unique(sites)) != len(sites) or np.any(np.abs(strengths) < 1e-10):
        raise ValueError("impurities need distinct sites and non-zero strengths")
    g_r = clean_green(size, energy, eta, t, dispersion)
    xy =np.stack([sites // size, sites % size], axis=1)
    delta_ab = xy[:, None, :] - xy[None, :, :]
    t_matrix = np.linalg.inv(np.diag(1.0 / strengths)
                             - g_r[delta_ab[..., 0] % size, delta_ab[..., 1] % size])
    n1, n2 = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    r_minus_a = np.stack([n1.ravel(), n2.ravel()], axis=1)[:, None, :] - xy[None, :, :]
    g_ra = g_r[r_minus_a[..., 0] % size, r_minus_a[..., 1] % size]
    g_ar = g_r[(-r_minus_a[..., 0]) % size, (-r_minus_a[..., 1]) % size]
    delta_g = np.einsum("ra,ab,rb->r", g_ra, t_matrix, g_ar, optimize=True)
    delta_ldos = (-np.imag(delta_g) / np.pi).reshape(size, size)
    total = delta_ldos + (-np.imag(g_r[0, 0]) / np.pi)
    return total.astype(np.float64), delta_ldos.astype(np.float64)


def qpi_lattice(delta_ldos: np.ndarray) -> np.ndarray:
    """|FFT| of the LDOS with its mean removed, on the reciprocal-lattice grid."""
    values = np.asarray(delta_ldos, dtype=float)
    return np.fft.fftshift(np.abs(np.fft.fft2(values - values.mean())))


def _canvas(output_size: int, extent: float, orientation_deg: float, mirror: bool) -> np.ndarray:
    """Cartesian canvas points mapped back into the model frame, (n, n, 2)."""
    axis = np.linspace(-extent, extent, output_size)
    qx, qy = np.meshgrid(axis, axis, indexing="ij")
    angle = np.radians(orientation_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.stack([qx, qy], axis=-1) @ rotation
    if mirror:
        points[..., 0] *= -1.0
    return points


def qpi_canvas(qpi: np.ndarray, mirror: bool = False, output_size: int = IMAGE_SIZE,
               extent: float = Q_EXTENT, orientation_deg: float = ORIENTATION_DEG) -> np.ndarray:
    """Interpolate a lattice-grid QPI periodically onto the cartesian window.

    The window reaches past the first Brillouin zone, so its corners show zone
    replicas.
    """
    points = _canvas(output_size, extent, orientation_deg, mirror)
    fractional = points @ np.linalg.inv(np.stack([B1, B2], axis=1)).T
    fractional = (fractional + 0.5) % 1.0 - 0.5
    size = qpi.shape[0]
    coordinates = np.stack([(fractional[..., 0] + 0.5) * size, (fractional[..., 1] + 0.5) * size])
    return map_coordinates(np.asarray(qpi, dtype=float), coordinates, order=1,
                           mode="wrap").astype(np.float32)


def fermi_canvas(energy: float, eta: float, t: dict | None = None, mirror: bool = False,
                 output_size: int = IMAGE_SIZE, extent: float = Q_EXTENT,
                 orientation_deg: float = ORIENTATION_DEG) -> np.ndarray:
    """Lorentzian-broadened A(k, E) on the same cartesian window as the QPI."""
    dispersion = eps(_canvas(output_size, extent, orientation_deg, mirror),
                     hoppings() if t is None else t)
    return ((eta / np.pi) / ((energy - dispersion) ** 2 + eta ** 2)).astype(np.float32)
