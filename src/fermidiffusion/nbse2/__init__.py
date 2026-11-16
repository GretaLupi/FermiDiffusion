"""1H-NbSe2: pyqula's band in numpy, the 3x3 CDW, T-matrix QPI and the training dataset.

    from fermidiffusion import nbse2
    qpi = nbse2.simulate_qpi_cdw(0.1, cdw=0.1, eta=0.02)    # eV; (3 CELLS)^2 lattice grid
    image = nbse2.qpi_canvas(qpi, extent=2.0)              # 1/Angstrom, cartesian
"""

from .model import A_NB, G_BRAGG, Model, base_model, perturbed_hoppings  # noqa: F401
from .qpi import (CELLS, IMPURITY_FRACTION, N_IMPURITIES, N_REALISATIONS,  # noqa: F401
                  fermi_canvas, qpi_canvas, simulate_qpi, supercell_green, supercell_ldos)

ETA_FRACTION = 0.07     # the TaSe2 pipeline's LDOS broadening, fraction of W (57 meV here)
SEED = 20261014


def bandwidth() -> float:
    """W (eV) of pyqula's band."""
    return base_model().bandwidth


def simulate_qpi_cdw(energy: float, cdw: float, eta: float | None = None, cells: int = CELLS,
                     n_realisations: int = N_REALISATIONS, n_impurities: int = N_IMPURITIES,
                     centre: str = "hollow", seed: int = SEED):
    """Disorder-averaged QPI of pyqula's band with a CDW of ``cdw`` eV peak to peak, at
    ``energy`` eV from E_F, fftshifted on the (3 cells)^2 Nb reciprocal grid."""
    model = base_model(cdw, centre)
    eta = ETA_FRACTION * model.bandwidth if eta is None else eta
    return simulate_qpi(model, energy, eta, seed, cells, n_realisations, n_impurities)[0]
