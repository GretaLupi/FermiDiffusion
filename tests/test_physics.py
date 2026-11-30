"""The forward models: regeneration of stored samples and independent checks."""

import sys
from pathlib import Path

import numpy as np
import pytest

from fermidiffusion import square_lattice as sq
from fermidiffusion.data import load_split
from fermidiffusion.tase2 import dataset as tase2_dataset
from fermidiffusion.tase2 import lattice, model, tmatrix

ROOT = Path(__file__).resolve().parents[1]
SQUARE = ROOT / "results" / "square_mirrored" / "dataset"
TASE2 = ROOT / "results" / "tase2_chiral" / "dataset"
NBSE2 = ROOT / "results" / "nbse2_tip" / "dataset"


def test_square_mirrored_regenerates():
    """The first test pair, both mirrors at all five energies, from the seeds alone. FFT round-off
    differs between machines at the 1e-16 level."""
    from fermidiffusion import square_mirrored as sm

    plan = sm.sample_pairs()
    stored = load_split(SQUARE / "test.npz")
    rows = np.flatnonzero(plan["pair_id"] == stored["pair_id"][0])
    assert len(rows) == 2 * (sm.N_ENERGIES + 1)
    for i in rows:              # sample_seed is the row of the plan, which seeds its impurities
        j = int(np.flatnonzero(stored["sample_seed"] == i)[0])
        qpi, fermi, ldos, eta, eta_fermi, width = sm._simulate_row(
            (int(i), float(plan["energy"][i]), list(plan["hoppings"][i]), float(plan["eta_fermi_fraction"][i])))
        for key in ("hamiltonian_id", "pair_id", "member", "energy_index", "hoppings", "energy", "is_zero"):
            assert np.array_equal(plan[key][i], stored[key][j]), key
        assert np.array_equal(fermi, stored["fermi"][j])
        assert (eta, eta_fermi, width) == (stored["eta_ldos"][j], stored["eta_fermi"][j], stored["bandwidth"][j])
        np.testing.assert_allclose(qpi, stored["qpi"][j], rtol=0, atol=1e-14)
        np.testing.assert_allclose(ldos, stored["ldos"][j], rtol=0, atol=1e-14)


def test_tase2_regenerates():
    """Chiral model, first test Hamiltonian: all eight samples, bit for bit (about a minute)."""
    new = tase2_dataset.generate("test", models=range(1), progress=False, model="chiral")
    stored = load_split(TASE2 / "test.npz")
    for key, value in new.items():
        assert np.array_equal(value, stored[key][:len(value)]), key


def test_nbse2_tip_regenerates():
    """First test Hamiltonian: all its maps seen through the tip, two per energy at their own heights
    (about a minute and a half).
    FFT round-off differs between machines at the 1e-16 level."""
    from fermidiffusion.nbse2 import tip

    new = tip.generate("test", models=range(1))
    stored = load_split(NBSE2 / "test.npz")
    for key, value in new.items():
        if key in ("qpi", "qpi_full"):
            np.testing.assert_allclose(value, stored[key][:len(value)], rtol=1e-12, atol=1e-14, err_msg=key)
        else:
            assert np.array_equal(value, stored[key][:len(value)]), key


def test_tase2_fit_reproduces_its_band():
    """The 12-shell model along Gamma-M-K-Gamma equals the band of the 2023 fit."""
    reference = np.loadtxt(model.DATA / "fit_2023" / "BANDS.OUT")[:, 1]
    gamma, m_point, k_point = np.zeros(2), lattice.B1 / 2, (lattice.B1 + lattice.B2) / 3
    path = []
    for start, stop, intervals in ((gamma, m_point, 33), (m_point, k_point, 19), (k_point, gamma, 38)):
        path.extend(start + (stop - start) * np.arange(intervals)[:, None] / intervals)
    path.append(gamma)
    assert np.max(np.abs(model.eps(np.asarray(path)) - reference)) < 1e-10


def dense_ldos(size, energy, eta, hoppings, impurities):
    """Reference: diagonalize the full lattice Hamiltonian. hoppings = {(d1, d2): t}."""
    n = size * size
    hamiltonian = np.zeros((n, n))
    for i in range(n):
        for (d1, d2), t in hoppings.items():
            hamiltonian[i, ((i // size + d1) % size) * size + (i % size + d2) % size] += t
    for site, v in impurities:
        hamiltonian[site, site] += v
    values, vectors = np.linalg.eigh(hamiltonian)
    return ((np.abs(vectors) ** 2) @ ((eta / np.pi) / ((energy - values) ** 2 + eta ** 2))).reshape(size, size)


def test_square_tmatrix_matches_diagonalization():
    size, energy, eta, (t1, t2, t3) = 12, 0.7, 0.3, (1.0, 0.35, 0.2)
    hoppings = {}
    for vectors, t in ((((1, 0), (-1, 0), (0, 1), (0, -1)), t1), (((1, 1), (1, -1), (-1, 1), (-1, -1)), t2),
                       (((2, 0), (-2, 0), (0, 2), (0, -2)), t3)):
        hoppings.update({v: t for v in vectors})
    impurities = [((2, 3), 1.5), ((7, 9), -2.0), ((10, 1), 0.8)]
    flat = [(x * size + y, v) for (x, y), v in impurities]
    expected = dense_ldos(size, energy, eta, hoppings, flat) - dense_ldos(size, energy, eta, hoppings, [])
    new = sq.impurity_ldos(energy, eta, (t1, t2, t3), impurities, size)
    np.testing.assert_allclose(new, expected, rtol=0, atol=1e-10)


def test_tase2_tmatrix_matches_diagonalization():
    size, eta = 12, 0.5
    t = model.hoppings()
    energy = model.band_energy_quantile(t, 0.3)[0]
    impurities = [(5, 4.0), (40, -6.5), (100, 3.0)]
    total, delta = tmatrix.impurity_ldos(size, energy, eta, impurities, t)
    np.testing.assert_allclose(total, dense_ldos(size, energy, eta, t, impurities), rtol=0, atol=1e-10)
    np.testing.assert_allclose(total - delta, dense_ldos(size, energy, eta, t, []), rtol=0, atol=1e-10)


def test_chiral_model_keeps_c6_and_breaks_the_mirrors():
    k = np.random.default_rng(0).normal(size=(200, 2)) * 0.15
    energy = model.chiral_eps(k)
    angle = np.pi / 3
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert np.max(np.abs(model.chiral_eps(k @ rotation.T) - energy)) < 1e-9
    theta = 2 * np.arctan2(lattice.A1[1], lattice.A1[0])
    mirror = np.array([[np.cos(theta), np.sin(theta)], [np.sin(theta), -np.cos(theta)]])
    assert np.max(np.abs(model.chiral_eps(k @ mirror.T) - energy)) > 1.0      # meV


def test_chiral_hoppings_follow_from_the_dft_band():
    """data/chiral_tR_12x12.npy is the Fourier transform of dft/results/sd_ekq.out."""
    sys.path.insert(0, str(ROOT / "dft" / "analysis"))
    try:
        from ekq_to_tR import chiral_tR
    finally:
        sys.path.pop(0)
    stored = np.load(model.DATA / "chiral_tR_12x12.npy")
    np.testing.assert_allclose(chiral_tR(), stored, rtol=0, atol=1e-12)


def test_perturbed_hoppings_keep_shells_together():
    t, factors = model.perturbed_hoppings(1000)
    base = model.hoppings()
    for key, value in t.items():
        assert value == pytest.approx(base[key] * factors[model.shell_index(*key)])
    assert all(0.8 * 0.8 <= f <= 1.2 * 1.2 for f in factors.values())


# ---------------------------------------------------------------- NbSe2 ----
def test_nbse2_unfolded_spectral_function():
    """Without a CDW, A(k, E) is the Lorentzian of the band; with one it still
    integrates to 1 over energy."""
    from fermidiffusion.nbse2 import model as nbse2

    k = np.random.default_rng(3).random((30, 2))
    m = nbse2.base_model()
    band = nbse2.eps(k, m.t) - m.mu
    np.testing.assert_allclose(m.spectral(k, 0.1, 0.02), (0.02 / np.pi) / ((0.1 - band) ** 2 + 0.02 ** 2),
                               rtol=1e-10)
    energies = np.linspace(-4.0, 4.0, 8001)
    cdw = nbse2.base_model(cdw=0.2)
    weight = np.trapz([cdw.spectral(k[:3], e, 0.02) for e in energies], energies, axis=0)
    np.testing.assert_allclose(weight, 1.0, atol=0.005)


def test_nbse2_model_input_masks_cdw_and_bragg_peaks():
    """Band pixels pass unchanged; everything else (CDW and Bragg discs, |q| outside
    0.1-0.9 |G|) becomes the band median; smoothing never pulls in masked pixels."""
    from fermidiffusion.nbse2.experiment import masks, model_input

    _, band = masks()
    image = np.random.default_rng(4).random((64, 64)).astype(np.float32)
    out = model_input(image)
    np.testing.assert_array_equal(out[band], image[band])
    assert np.all(out[~band] == np.median(image[band]))
    spiked = image.copy()
    spiked[~band] = 1e6
    np.testing.assert_allclose(model_input(spiked, 0.9), model_input(image, 0.9), rtol=1e-6)


def test_chiral_hopping_map_and_ensemble():
    """The chiral map reproduces chiral_eps; its ensemble keeps inversion and the chirality
    (the two orbits of a 12-vector shell keep their ratio)."""
    from fermidiffusion.tase2.lattice import k_grid
    from fermidiffusion.tase2.model import chiral_eps, chiral_hopping_map, eps, perturbed_chiral_hoppings, shell_index

    base = chiral_hopping_map()
    k = k_grid(24)
    np.testing.assert_allclose(eps(k, base), chiral_eps(k), atol=1e-9)
    t, factors = perturbed_chiral_hoppings(1000)
    assert all(t[(n1, n2)] == pytest.approx(t[(-n1, -n2)]) for n1, n2 in t)
    for key, value in t.items():
        assert value == pytest.approx(base[key] * factors[shell_index(*key)])
