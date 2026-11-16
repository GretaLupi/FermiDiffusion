"""Cross-check of the dispersions against pyqula (pip install -e ".[verify]").

The forward models are written directly in numpy for speed; these tests check
them against pyqula's tight-binding Hamiltonians on a uniform k-grid.
"""

import numpy as np
import pytest

from fermidiffusion import square_lattice
from fermidiffusion.tase2 import lattice, model

geometry = pytest.importorskip("pyqula.geometry")


def pyqula_band(g, hoppings, size):
    hk = g.get_hamiltonian(tij=list(hoppings)).get_hk_gen()
    frac = np.arange(size) / size
    return np.array([[np.linalg.eigvalsh(hk([f1, f2, 0.0]))[0] for f2 in frac] for f1 in frac])


def test_square_lattice_dispersion():
    hoppings = (1.0, 0.37, 0.21)
    np.testing.assert_allclose(square_lattice.dispersion(hoppings, 16),
                               pyqula_band(geometry.square_lattice(), hoppings, 16), atol=1e-10)


def pyqula_nbse2():
    from pyqula import specialhamiltonian
    return specialhamiltonian.NbSe2(normalize=False)


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def test_nbse2_cdw_tmatrix_matches_pyqula_lattice():
    """The CDW supercell T-matrix against diagonalizing pyqula's real-space 12 x 12
    lattice with our on-site CDW potential and half-filling level added."""
    from fermidiffusion.nbse2 import model as nbse2
    from fermidiffusion.nbse2.qpi import supercell_green, supercell_ldos

    cells, energy, eta = 4, 0.1, 0.05
    size = 3 * cells
    model = nbse2.base_model(cdw=0.2)
    lattice = pyqula_nbse2().get_supercell(size)
    hamiltonian = dense(lattice.get_hk_gen()([0.0, 0.0, 0.0]))
    hamiltonian -= np.eye(len(hamiltonian)) * hamiltonian[0, 0].real    # pyqula's filling shift
    positions = np.array(lattice.geometry.r)[:, :2]                       # offset by half a cell
    basis = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2]])
    n = np.rint((positions - positions[0]) @ np.linalg.inv(basis)).astype(int) % size
    flat = n[:, 0] * size + n[:, 1]
    offset = (n + 1) % 3 - 1
    hamiltonian += np.diag(model.onsite[(offset[:, 0] + 1) * 3 + offset[:, 1] + 1] - model.mu)

    def ldos(impurities):
        matrix = hamiltonian.copy()
        for site, v in impurities:
            i = np.flatnonzero(flat == site)[0]
            matrix[i, i] += v
        values, vectors = np.linalg.eigh(matrix)
        out = np.zeros(size * size)
        out[flat] = (np.abs(vectors) ** 2) @ ((eta / np.pi) / ((energy - values) ** 2 + eta ** 2))
        return out.reshape(size, size)

    impurities = [(5, 0.3), (40, -0.25), (100, 0.15), (77, 0.2)]
    total, delta = supercell_ldos(supercell_green(model.hamiltonian(nbse2.mesh(cells)), energy, eta),
                                  impurities)
    np.testing.assert_allclose(total, ldos(impurities), rtol=0, atol=1e-10)
    np.testing.assert_allclose(total - delta, ldos([]), rtol=0, atol=1e-10)


def test_tase2_12shell_dispersion():
    """pyqula's triangular lattice uses the same 120-degree basis, so fractional k agree."""
    size = 12
    ours = model.eps(lattice.k_grid(size))
    np.testing.assert_allclose(ours, pyqula_band(geometry.triangular_lattice(), model.shell_hoppings(), size),
                               atol=1e-10)
