"""1H-NbSe2 on the triangular Nb lattice: band, training ensemble, 3x3 CDW, spectral function.

The band is pyqula's ``specialhamiltonian.NbSe2``: five hopping shells (in eV) on
the triangular lattice, at half filling. It is written here in numpy so the
dataset needs no pyqula; tests/test_pyqula.py checks it against pyqula.

Every model is built on the 3 x 3 supercell (A = 3 a1, 3 a2; nine Nb sites at the
atomic offsets OFFSETS), so the CDW and the band share one code path:

    H_ij(K) = sum_R t(o_j + 3 R - o_i) exp(2 pi i K.R) + V_i delta_ij - mu,

with K in fractional coordinates of the supercell reciprocal lattice. The CDW is
the 3Q potential sum_j cos(Q_j . (r - r_c)), Q_j = G_j / 3, scaled to ``cdw`` eV
peak to peak with zero mean and centred on a hollow site; mu keeps half filling.
pyqula's own NbSe2(cdw=...) fails in 0.0.92 and 0.0.94 (cnpot() got an
unexpected keyword 'angle'), so it cannot be the reference for the CDW.

The Fermi-surface target is the unfolded spectral function: the supercell
Green's function projected onto the primitive Bloch state of k,
A(k, E) = -Im u^+ G(K) u / pi with u_j = exp(2 pi i k.o_j) / 3 and K = 3 k.
Without a CDW it is the Lorentzian of the band at k.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

A_NB = 3.44                     # Angstrom, Nb-Nb spacing of 1H-NbSe2
# pyqula's triangular lattice, a1 = (1, 0) and a2 = (-1/2, sqrt3/2), scaled to A_NB
A1 = A_NB * np.array([1.0, 0.0])
A2 = A_NB * np.array([-0.5, np.sqrt(3) / 2])
B1, B2 = 2 * np.pi * np.linalg.inv(np.array([A1, A2])).T
G_BRAGG = float(np.linalg.norm(B1))       # 4 pi / (sqrt3 a)

PYQULA_SHELLS = (0.02126916, 0.08462639, 0.00504899, -0.00906057, -0.00572983)  # eV
OFFSETS = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])          # pyqula's site order
CDW_CENTRES = {"hollow": (2 / 3, 1 / 3), "atom": (0.0, 0.0)}                     # atomic fractions
FILLING_MESH = 36               # supercell k-mesh for the half-filling level and band quantiles


def shell_vectors(n_shells: int = len(PYQULA_SHELLS)) -> list[list[tuple[int, int]]]:
    """Lattice vectors (n1, n2) of the first n_shells neighbour shells, nearest first."""
    basis = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2]])
    span = range(-2 * n_shells, 2 * n_shells + 1)
    vectors = [(n1, n2) for n1 in span for n2 in span if (n1, n2) != (0, 0)]
    lengths = np.round([np.linalg.norm(np.array(v) @ basis) for v in vectors], 8)
    shells = sorted(set(lengths))[:n_shells]
    return [[v for v, d in zip(vectors, lengths) if d == shell] for shell in shells]


def hoppings(factors=None) -> dict[tuple[int, int], float]:
    """{(n1, n2): t in eV} of pyqula's band, each shell scaled by ``factors``."""
    factors = np.ones(len(PYQULA_SHELLS)) if factors is None else factors
    return {v: t * f for vs, t, f in zip(shell_vectors(), PYQULA_SHELLS, factors) for v in vs}


def perturbed_hoppings(seed: int, shell_sigma: float = 0.08, global_sigma: float = 0.04,
                       clip: tuple[float, float] = (0.8, 1.2)):
    """One Hamiltonian of the training ensemble, drawn as for TaSe2.

    Each shell is scaled by its own factor ~ N(1, shell_sigma^2) and the whole
    band by one ~ N(1, global_sigma^2), both clipped to ``clip``; scaling whole
    shells keeps every lattice symmetry. Returns (hopping map, shell factors).
    """
    rng = np.random.default_rng(seed)
    global_factor = float(np.clip(rng.normal(1.0, global_sigma), *clip))
    factors = np.array([global_factor * float(np.clip(rng.normal(1.0, shell_sigma), *clip))
                        for _ in PYQULA_SHELLS])
    return hoppings(factors), factors


def eps(frac: np.ndarray, t: dict) -> np.ndarray:
    """Band (eV, before the half-filling shift) at fractional k = f1 b1 + f2 b2, (..., 2)."""
    vectors = np.array(list(t))
    values = np.array(list(t.values()))
    return np.cos(2 * np.pi * np.asarray(frac) @ vectors.T) @ values


def cdw_potential(cdw: float, centre: str = "hollow") -> np.ndarray:
    """On-site energies (eV) of the nine supercell sites, in the order of OFFSETS."""
    basis = np.array([A1, A2])
    r = OFFSETS @ basis - np.array(CDW_CENTRES[centre]) @ basis
    v = np.cos(r @ (np.array([B1, B2, B1 - B2]) / 3).T).sum(axis=1)
    v = cdw * (v - v.min()) / (v.max() - v.min())
    return v - v.mean()


def mesh(n: int) -> np.ndarray:
    """The n x n fractional mesh m / n, shape (n, n, 2)."""
    f = np.arange(n) / n
    return np.stack(np.meshgrid(f, f, indexing="ij"), axis=-1)


@dataclass(frozen=True, eq=False)
class Model:
    """One NbSe2 Hamiltonian: hoppings (eV) and a CDW of ``cdw`` eV peak to peak."""

    t: dict
    cdw: float = 0.0
    centre: str = "hollow"

    @cached_property
    def _terms(self):
        # (i, j, R, t) for every hopping t(o_j + 3 R - o_i) inside the supercell blocks
        rows = []
        for i, o_i in enumerate(OFFSETS):
            for d, t in self.t.items():
                target = o_i + np.array(d)
                o_j = (target + 1) % 3 - 1
                j = int((o_j[0] + 1) * 3 + (o_j[1] + 1))
                rows.append((i, j, (target - o_j) // 3, t))
        i, j, R, t = zip(*rows)
        scatter = np.zeros((len(rows), 81))
        scatter[np.arange(len(rows)), np.array(i) * 9 + np.array(j)] = 1.0
        return np.array(R), np.array(t), scatter

    def bloch(self, K: np.ndarray) -> np.ndarray:
        """Supercell H(K) without CDW and filling shift, (..., 9, 9)."""
        K = np.asarray(K, dtype=float)
        R, t, scatter = self._terms
        phases = t * np.exp(2j * np.pi * (K @ R.T))                 # (..., terms)
        return (phases @ scatter).reshape(K.shape[:-1] + (9, 9))

    @cached_property
    def onsite(self) -> np.ndarray:
        return cdw_potential(self.cdw, self.centre)

    @cached_property
    def spectrum(self) -> np.ndarray:
        """Sorted eigenvalues (eV, before the shift) on the FILLING_MESH^2 supercell mesh."""
        h = self.bloch(mesh(FILLING_MESH)) + np.diag(self.onsite)
        return np.sort(np.linalg.eigvalsh(h).ravel())

    @cached_property
    def mu(self) -> float:
        """Half-filling level: E_F sits at zero energy."""
        levels = self.spectrum
        return float(0.5 * (levels[len(levels) // 2 - 1] + levels[len(levels) // 2]))

    def hamiltonian(self, K: np.ndarray) -> np.ndarray:
        """H(K) in eV from E_F, (..., 9, 9)."""
        return self.bloch(K) + np.diag(self.onsite - self.mu)

    @cached_property
    def bandwidth(self) -> float:
        """Width W (eV) of the band without the CDW, which scales eta and the impurities."""
        band = eps(mesh(3 * FILLING_MESH), self.t)
        return float(band.max() - band.min())

    def energy_quantile(self, quantile: float) -> float:
        """Energy (eV from E_F) below which ``quantile`` of all states lie."""
        return float(np.quantile(self.spectrum, quantile) - self.mu)

    def spectral(self, frac: np.ndarray, energy: float, eta: float) -> np.ndarray:
        """Unfolded A(k, E) at fractional primitive k, (...)."""
        frac = np.asarray(frac, dtype=float)
        green = np.linalg.inv((energy + 1j * eta) * np.eye(9) - self.hamiltonian((3 * frac) % 1.0))
        u = np.exp(2j * np.pi * frac @ OFFSETS.T) / 3.0
        return -np.imag(np.einsum("...i,...ij,...j->...", u.conj(), green, u)) / np.pi


def base_model(cdw: float = 0.0, centre: str = "hollow") -> Model:
    """pyqula's band, unperturbed."""
    return Model(hoppings(), cdw, centre)
