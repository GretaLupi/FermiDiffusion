#!/usr/bin/env python3
"""Parse eigenvalues from a Quantum ESPRESSO 'bands' or 'scf' output.

Returns k-points (cartesian, units of 2*pi/alat) and an (nk, nbnd) eigenvalue
array in eV. Handles the verbosity='high' layout, where each k-point block may be
followed by an 'occupation numbers' section that must not be mistaken for more
eigenvalues.
"""
import re
import sys

import numpy as np

KLINE = re.compile(r"^\s+k =\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*\(")
FLOAT = re.compile(r"-?\d+\.\d+")


def read_eigenvalues(path, nbnd=None):
    lines = open(path, errors="replace").read().splitlines()

    if nbnd is None:
        for ln in lines:
            if "number of Kohn-Sham states" in ln:
                nbnd = int(ln.split("=")[1])
                break
    if nbnd is None:
        sys.exit(f"could not determine nbnd from {path}")

    kpts, eigs = [], []
    i = 0
    n = len(lines)
    while i < n:
        m = KLINE.match(lines[i])
        if not m or "bands (ev)" not in lines[i]:
            i += 1
            continue
        kpts.append([float(m.group(j)) for j in (1, 2, 3)])
        vals = []
        i += 1
        while i < n and len(vals) < nbnd:
            s = lines[i]
            # stop if we run into the occupations block or the next k-point
            if "occupation numbers" in s or KLINE.match(s):
                break
            vals.extend(float(x) for x in FLOAT.findall(s))
            i += 1
        if len(vals) != nbnd:
            sys.exit(f"k-point {len(kpts)}: got {len(vals)} eigenvalues, "
                     f"expected {nbnd}")
        eigs.append(vals)

    if not kpts:
        sys.exit(f"no eigenvalues found in {path}")
    return np.array(kpts), np.array(eigs), nbnd


def fermi_energy(path):
    ef = None
    for ln in open(path, errors="replace"):
        if "the Fermi energy is" in ln:
            ef = float(ln.split()[-2])
    return ef


def kpath_distance(kpts):
    """Cumulative distance along the path, with zero-length steps at breaks."""
    d = np.zeros(len(kpts))
    d[1:] = np.cumsum(np.linalg.norm(np.diff(kpts, axis=0), axis=1))
    return d


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../results/sd_bands.out"
    k, e, nbnd = read_eigenvalues(path)
    print(f"{path}: {len(k)} k-points, {nbnd} bands")
    print(f"eigenvalue range: {e.min():.3f} .. {e.max():.3f} eV")
