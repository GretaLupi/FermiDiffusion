"""Exact T-matrix QPI of point impurities in an NbSe2 model, on the 3x3 supercell.

On a periodic (3 cells)^2 Nb lattice, with the 9 x 9 supercell Green's function

    g(R)[i, j] = G0(site i of cell 0, site j of cell R) = (1/N) sum_K G(K) exp(-2 pi i K.R),
    T = [diag(1/V) - G0(a, b)]^-1,
    drho(r) = -Im sum_ab G0(r, a) T_ab G0(b, r) / pi,

each QPI map is |FFT| of the total LDOS (clean, which carries the CDW
modulation, plus drho) averaged over impurity configurations. The impurity
recipe is the TaSe2 dataset's scaled by the bandwidth W: N_IMPURITIES per
configuration with |V| ~ U(0.21, 0.50) W and random signs (TaSe2: 3-7 meV for
W = 14 meV). Canvases interpolate lattice-grid maps onto a cartesian window.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from ..tase2.tmatrix import qpi_lattice
from .model import B1, B2, Model, mesh

CELLS = 30                         # supercells per side: a 90 x 90 Nb lattice
IMPURITY_FRACTION = (0.21, 0.50)   # |V|, fraction of W
N_IMPURITIES = 10
N_REALISATIONS = 100


def supercell_green(h: np.ndarray, energy: float, eta: float) -> np.ndarray:
    """g(R), (cells, cells, 9, 9), from H(K) on the cells x cells supercell mesh."""
    cells = h.shape[0]
    green_k = np.linalg.inv((energy + 1j * eta) * np.eye(h.shape[-1]) - h)
    return np.fft.fft2(green_k, axes=(0, 1)) / cells ** 2


def supercell_ldos(g: np.ndarray, impurities):
    """(total LDOS, impurity-induced LDOS) on the (3 cells)^2 Nb lattice.

    ``impurities`` holds (flat Nb site n1 * 3 cells + n2, V) pairs at distinct
    sites. Nb site n = 3 m + offset lies in cell m.
    """
    cells = g.shape[0]
    size = 3 * cells
    n = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), -1).reshape(-1, 2)
    offset = (n + 1) % 3 - 1
    cell = ((n - offset) // 3) % cells
    orbital = (offset[:, 0] + 1) * 3 + (offset[:, 1] + 1)

    sites = np.asarray([s for s, _ in impurities], dtype=int)
    strengths = np.asarray([v for _, v in impurities], dtype=float)
    if len(np.unique(sites)) != len(sites) or np.any(np.abs(strengths) < 1e-10):
        raise ValueError("impurities need distinct sites and non-zero strengths")
    ca, oa = cell[sites], orbital[sites]

    def green(cell_from, orb_from, cell_to, orb_to):
        # G0(from, to) = g(m_to - m_from)[o_from, o_to]
        d = (cell_to - cell_from) % cells
        return g[d[..., 0], d[..., 1], orb_from, orb_to]

    t_matrix = np.linalg.inv(np.diag(1.0 / strengths)
                             - green(ca[:, None], oa[:, None], ca[None, :], oa[None, :]))
    g_ra = green(cell[:, None], orbital[:, None], ca[None, :], oa[None, :])
    g_ar = green(ca[None, :], oa[None, :], cell[:, None], orbital[:, None])
    delta = -np.imag(np.einsum("ra,ab,rb->r", g_ra, t_matrix, g_ar, optimize=True)) / np.pi
    clean = -np.imag(g[0, 0][orbital, orbital]) / np.pi
    return (clean + delta).reshape(size, size), delta.reshape(size, size)


def draw_impurities(rng, width: float, n_impurities: int = N_IMPURITIES, size: int = 3 * CELLS):
    """(flat site, V) at distinct sites, |V| ~ U(IMPURITY_FRACTION) * width, random sign."""
    sites = rng.choice(size * size, size=n_impurities, replace=False)
    magnitudes = rng.uniform(*IMPURITY_FRACTION, size=n_impurities) * width
    signs = rng.choice([-1.0, 1.0], size=n_impurities)
    return [(int(s), float(m * g)) for s, m, g in zip(sites, magnitudes, signs)]


def simulate_qpi(model: Model, energy: float, eta: float, seed, cells: int = CELLS,
                 n_realisations: int = N_REALISATIONS, n_impurities: int = N_IMPURITIES):
    """(disorder-averaged |FFT| of the total LDOS fftshifted on the (3 cells)^2 Nb grid,
    total LDOS of configuration 0, its impurity part). ``energy`` in eV from E_F."""
    g = supercell_green(model.hamiltonian(mesh(cells)), energy, eta)
    rng = np.random.default_rng(seed)
    total, first = np.zeros((3 * cells, 3 * cells)), None
    for _ in range(n_realisations):
        ldos, delta = supercell_ldos(g, draw_impurities(rng, model.bandwidth, n_impurities, 3 * cells))
        total += qpi_lattice(ldos)
        first = (ldos, delta) if first is None else first
    return total / n_realisations, first[0], first[1]


def canvas_points(extent: float, output_size: int, orientation_deg: float = 0.0) -> np.ndarray:
    """Fractional primitive k of a cartesian window of +/-extent 1/Angstrom, (n, n, 2).

    ``orientation_deg`` rotates the lattice in the window: the Bragg peak b1 sits
    at 30 + orientation_deg degrees. The first array axis is q_x.
    """
    axis = np.linspace(-extent, extent, output_size)
    qx, qy = np.meshgrid(axis, axis, indexing="ij")
    angle = np.radians(orientation_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.stack([qx, qy], axis=-1) @ rotation
    return points @ np.linalg.inv(np.stack([B1, B2], axis=1)).T


def qpi_canvas(qpi: np.ndarray, extent: float, output_size: int = 129,
               orientation_deg: float = 0.0) -> np.ndarray:
    """A lattice-grid QPI interpolated periodically onto the window of ``canvas_points``.
    Beyond the first Brillouin zone the window shows periodic replicas."""
    fractional = (canvas_points(extent, output_size, orientation_deg) + 0.5) % 1.0 - 0.5
    size = qpi.shape[0]
    coordinates = np.stack([(fractional[..., 0] + 0.5) * size, (fractional[..., 1] + 0.5) * size])
    return map_coordinates(np.asarray(qpi, dtype=float), coordinates, order=1, mode="wrap")


def fermi_canvas(model: Model, energy: float, eta: float, extent: float, output_size: int = 64,
                 orientation_deg: float = 0.0) -> np.ndarray:
    """Unfolded A(k, E) on the window of ``canvas_points``."""
    return model.spectral(canvas_points(extent, output_size, orientation_deg), energy, eta)
