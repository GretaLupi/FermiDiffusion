#!/usr/bin/env python3
"""t(R) of the chiral TaSe2 model from the PBE band on the 12 x 12 k-mesh.

The star-of-David band at E_F is isolated, so H(k) = E(k) and t(R) is its
discrete Fourier transform on the mesh, with no Wannier gauge:

    eps(k) = sum_R t(R) exp(i k.R),   t(n1 a1 + n2 a2) = (1/144) sum_k E(k) exp(-i k.R).

    python dft/analysis/ekq_to_tR.py                 # check against the stored file
    python dft/analysis/ekq_to_tR.py --write         # overwrite it

Input: results/sd_ekq.out (the 144-point mesh) and the Fermi energy of
results/sd_scf2.out, the SCF that mesh was run from. Output: a (12, 12) complex
array in meV, indexed by the lattice coordinates (n1, n2) of R in the basis of
the QE cell vectors a(1), a(2), which is
src/fermidiffusion/tase2/data/chiral_tR_12x12.npy.
"""
import argparse
from pathlib import Path

import numpy as np

from parse_bands import fermi_energy, read_eigenvalues

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
STORED = HERE.parents[1] / "src" / "fermidiffusion" / "tase2" / "data" / "chiral_tR_12x12.npy"
MESH = 12


def reciprocal_vectors(path):
    """b(1), b(2) from the header of a QE output, in units of 2 pi / alat."""
    rows = [line for line in open(path, errors="replace") if line.strip().startswith(("b(1) =", "b(2) ="))]
    return np.array([[float(x) for x in row.split("(")[2].split(")")[0].split()[:2]] for row in rows[:2]])


def chiral_tR(ekq=RESULTS / "sd_ekq.out", scf=RESULTS / "sd_scf2.out"):
    k, energies, nbnd = read_eigenvalues(ekq)
    ef = fermi_energy(scf)
    crossing = [j for j in range(nbnd) if energies[:, j].min() < ef < energies[:, j].max()]
    if len(crossing) != 1:
        raise ValueError(f"expected one band at E_F = {ef} eV, found {crossing}")

    # k in crystal coordinates of b(1), b(2); QE prints six decimals, so the
    # points sit on the mesh to about 1e-3 of a mesh step.
    crystal = np.linalg.solve(reciprocal_vectors(ekq).T, k[:, :2].T).T * MESH
    index = np.rint(crystal).astype(int)
    if np.abs(crystal - index).max() > 1e-2 or len({tuple(i) for i in index % MESH}) != MESH * MESH:
        raise ValueError("the k-points are not the full 12 x 12 mesh")

    band = np.zeros((MESH, MESH))
    band[index[:, 0] % MESH, index[:, 1] % MESH] = 1e3 * (energies[:, crossing[0]] - ef)
    return np.fft.fft2(band) / MESH**2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help=f"overwrite {STORED.name}")
    args = parser.parse_args()
    t = chiral_tR()
    if args.write:
        np.save(STORED, t)
        print(f"wrote {STORED}")
    else:
        stored = np.load(STORED)
        print(f"max |t - stored| = {np.abs(t - stored).max():.3g} meV  (on-site {t[0, 0].real:.4f} meV)")
