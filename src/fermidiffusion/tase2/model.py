"""Single-band models of the 1T-TaSe2 star-of-David band. Energies in meV.

12-shell fit (used for the current results). One hopping per shell of the
triangular superlattice, fitted in 2023 to the DFT band along Gamma-M-K-Gamma.
``data/fit_2023`` holds the hoppings, the fitted band (BANDS.OUT) and the DFT
band. Every vector of a shell carries the same hopping, so inversion, C6 and
the mirrors are kept.

Chiral model (``MODELS["chiral"]``). t(R) from a Fourier transform of our own
PBE band on a 12 x 12 k-mesh (``data/chiral_tR_12x12.npy``; the DFT run is in
``dft/``). The 12-vector shells split into two orbits of six with different
hoppings, which breaks the mirrors.
"""

from __future__ import annotations

from collections import defaultdict
from importlib.resources import files

import numpy as np

from .lattice import A1, A2, k_grid

DATA = files(__package__) / "data"


def shell_index(n1: int, n2: int) -> int:
    """|n1 A1 + n2 A2|^2 / a^2, which labels the shell of a lattice vector."""
    return n1 * n1 + n2 * n2 - n1 * n2


# ------------------------------------------------------- 12-shell fit ----
def shell_hoppings() -> np.ndarray:
    """The 12 fitted hoppings, nearest shell first."""
    return np.loadtxt(DATA / "fit_2023" / "hoppings.dat", skiprows=1)[:, 1]


def hoppings() -> dict[tuple[int, int], float]:
    """{(n1, n2): t} for all 96 vectors of the 12-shell fit, both R and -R."""
    vectors = [(n1, n2) for n1 in range(-10, 11) for n2 in range(-10, 11)
               if shell_index(n1, n2) > 0]
    shells = sorted({shell_index(*v) for v in vectors})
    out = {}
    for value, shell in zip(shell_hoppings(), shells):
        for n1, n2 in vectors:
            if shell_index(n1, n2) == shell:
                out[(n1, n2)] = float(value)
    return out


def eps(kxy, t: dict | None = None) -> np.ndarray:
    """Band energy at cartesian k (..., 2) for the hopping map t (default: the fit)."""
    t = t or hoppings()
    k = np.atleast_2d(np.asarray(kxy, float).reshape(-1, 2))
    energy = np.zeros(len(k))
    for (n1, n2), value in t.items():
        energy += value * np.cos(k @ (n1 * A1 + n2 * A2))
    return energy.reshape(np.shape(kxy)[:-1])


def perturbed_hoppings(seed: int, shell_sigma: float = 0.08, global_sigma: float = 0.04,
                       clip: tuple[float, float] = (0.8, 1.2)):
    """One Hamiltonian of the training ensemble.

    Each shell is scaled by its own factor ~ N(1, shell_sigma^2) and the whole
    model by one ~ N(1, global_sigma^2), both clipped to ``clip``. Scaling whole
    shells keeps every symmetry of the fit. Returns (hopping map, {shell: factor}).
    """
    rng = np.random.default_rng(seed)
    base = hoppings()
    groups = defaultdict(list)
    for key in base:
        groups[shell_index(*key)].append(key)
    global_factor = float(np.clip(rng.normal(1.0, global_sigma), *clip))
    factors, perturbed = {}, {}
    for shell, keys in sorted(groups.items()):
        factors[shell] = global_factor * float(np.clip(rng.normal(1.0, shell_sigma), *clip))
        for key in keys:
            perturbed[key] = float(base[key] * factors[shell])
    return perturbed, factors


def band_energy_quantile(t: dict, quantile: float, grid_size: int = 192):
    """(energy at the given band quantile, band minimum, band maximum)."""
    energies = eps(k_grid(grid_size), t)
    return float(np.quantile(energies, quantile)), float(energies.min()), float(energies.max())


# ------------------------------------------------------- chiral model ----
def chiral_hoppings(tolerance: float = 1e-5):
    """Cartesian R (m, 2) and t(R) (m,) of the chiral model.

    A Fourier transform on an N x N mesh fixes t(R) only modulo N lattice
    vectors. Each residue class is represented by its shortest R, and where
    several are equally short they share the hopping equally; any other choice
    breaks the threefold symmetry of eps(k).
    """
    t = np.load(DATA / "chiral_tR_12x12.npy").real
    size = t.shape[0]
    vectors, values = [], []
    for n1 in range(size):
        for n2 in range(size):
            candidates = [(n1 + p * size) * A1 + (n2 + q * size) * A2
                          for p in range(-3, 4) for q in range(-3, 4)]
            lengths = np.array([v @ v for v in candidates])
            best = [v for v, d in zip(candidates, lengths)
                    if d <= lengths.min() * (1 + tolerance) + tolerance]
            vectors.extend(best)
            values.extend([t[n1, n2] / len(best)] * len(best))
    return np.array(vectors), np.array(values)


def chiral_hopping_map() -> dict[tuple[int, int], float]:
    """The chiral model as {(n1, n2): t}, on-site (0, 0) included, for eps() and the T-matrix."""
    vectors, values = chiral_hoppings()
    n = np.rint(vectors @ np.linalg.inv(np.array([A1, A2]))).astype(int)
    out = defaultdict(float)
    for (n1, n2), value in zip(n, values):
        out[(int(n1), int(n2))] += float(value)
    return dict(out)


def perturbed_chiral_hoppings(seed: int, shell_sigma: float = 0.08, global_sigma: float = 0.04,
                              clip: tuple[float, float] = (0.8, 1.2)):
    """One Hamiltonian of the chiral ensemble, drawn as ``perturbed_hoppings``: each shell
    (both of its chiral orbits together, so the chirality is kept) times its own factor,
    the whole band times a global one; the on-site energy stays. Returns (map, {shell: factor})."""
    rng = np.random.default_rng(seed)
    base = chiral_hopping_map()
    groups = defaultdict(list)
    for key in base:
        groups[shell_index(*key)].append(key)
    global_factor = float(np.clip(rng.normal(1.0, global_sigma), *clip))
    factors, perturbed = {0: 1.0}, {(0, 0): base[(0, 0)]}
    for shell, keys in sorted(groups.items()):
        if shell == 0:
            continue
        factors[shell] = global_factor * float(np.clip(rng.normal(1.0, shell_sigma), *clip))
        for key in keys:
            perturbed[key] = float(base[key] * factors[shell])
    return perturbed, factors


MODELS = {"12shell": perturbed_hoppings, "chiral": perturbed_chiral_hoppings}


def chiral_eps(kxy) -> np.ndarray:
    vectors, values = chiral_hoppings()
    k = np.atleast_2d(np.asarray(kxy, dtype=float).reshape(-1, 2))
    return np.real(np.exp(1j * (k @ vectors.T)) @ values).reshape(np.asarray(kxy).shape[:-1])
