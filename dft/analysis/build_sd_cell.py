#!/usr/bin/env python3
"""Build the sqrt13 x sqrt13 Star-of-David supercell of monolayer 1T-TaSe2,
seeded with the SD lattice distortion, and write a QE relax input.

WHY A SEED IS ESSENTIAL. Perfect 1T is a stationary point of the energy: a
relaxation started there will sit on the saddle and never fall into the Star of
David. We displace the 12 non-central Ta of each cluster radially inward by
amounts taken from the known 1T-TaS2 SD geometry, then let QE relax everything.

Cluster geometry (a = 3.5098 A):
    centre    1 Ta
    inner ring 6 Ta at a          -> pulled in by INNER_SHIFT
    outer ring 6 Ta at sqrt3 a    -> pulled in by OUTER_SHIFT
Se atoms start undistorted; the relaxation places them.
"""
import numpy as np

A = 3.50985            # in-plane lattice constant, Angstrom (MP mp-aaaaaqto)
CZ = 20.0              # cell height with vacuum
ZSE = 1.62750          # Se height above/below the Ta plane
INNER_SHIFT = 0.10     # Angstrom, inner ring pulled toward the centre
OUTER_SHIFT = 0.20     # Angstrom, outer ring pulled in further
M = np.array([[4, 1], [-1, 3]], dtype=int)     # sqrt13 supercell, det = 13

a1 = np.array([A, 0.0])
a2 = np.array([-A/2, A*np.sqrt(3)/2])
A1 = M[0, 0]*a1 + M[0, 1]*a2
A2 = M[1, 0]*a1 + M[1, 1]*a2


def coset_reps():
    Minv = np.linalg.inv(M)
    reps = []
    for n1 in range(-8, 9):
        for n2 in range(-8, 9):
            f = np.array([n1, n2]) @ Minv
            if all(-1e-9 <= x < 1-1e-9 for x in f):
                reps.append((n1, n2))
    assert len(reps) == 13
    return reps


def min_image(v):
    """Shortest equivalent of an in-plane vector under the supercell lattice."""
    best = v
    for s1 in range(-2, 3):
        for s2 in range(-2, 3):
            w = v + s1*A1 + s2*A2
            if np.dot(w, w) < np.dot(best, best):
                best = w
    return best


def build(inner=INNER_SHIFT, outer=OUTER_SHIFT):
    reps = coset_reps()
    ta = np.array([t[0]*a1 + t[1]*a2 for t in reps])
    centre = ta[0]
    d = np.array([np.linalg.norm(min_image(p-centre)) for p in ta])
    shell = np.zeros(13, dtype=int)
    shell[np.abs(d-A) < 1e-3] = 1
    shell[np.abs(d-A*np.sqrt(3)) < 1e-3] = 2
    assert (shell == 1).sum() == 6 and (shell == 2).sum() == 6, \
        f"shell counts wrong: {np.bincount(shell)}"

    ta_d = ta.copy()
    for i in range(13):
        if shell[i] == 0:
            continue
        v = min_image(ta[i]-centre)
        u = v/np.linalg.norm(v)
        ta_d[i] = ta[i] - u*(inner if shell[i] == 1 else outer)

    se_off1 = (2*a1 + a2)/3.0        # (2/3, 1/3) in primitive coords
    se_off2 = (a1 + 2*a2)/3.0        # (1/3, 2/3)
    atoms = []
    for p in ta_d:
        atoms.append(("Ta", p[0], p[1], 0.0))
    for p in ta:                     # Se start from the UNdistorted Ta lattice
        atoms.append(("Se", p[0]+se_off1[0], p[1]+se_off1[1], -ZSE))
        atoms.append(("Se", p[0]+se_off2[0], p[1]+se_off2[1], +ZSE))
    return atoms, shell, d, ta, ta_d


def qe_input(atoms, pseudo="__PSEUDO__", ecutwfc="__ECUTWFC__",
             ecutrho="__ECUTRHO__", nk="__NK__"):
    L = []
    L.append("&CONTROL")
    L.append("  calculation  = 'relax'")
    L.append("  prefix       = 'sd'")
    L.append("  outdir       = './out'")
    L.append(f"  pseudo_dir   = '{pseudo}'")
    L.append("  verbosity    = 'high'")
    L.append("  tprnfor      = .true.")
    L.append("  forc_conv_thr = 1.0d-3")
    L.append("  etot_conv_thr = 1.0d-4")
    L.append("  nstep        = 200")
    L.append("/")
    L.append("&SYSTEM")
    L.append("  ibrav = 0")
    L.append(f"  nat   = {len(atoms)}")
    L.append("  ntyp  = 2")
    L.append(f"  ecutwfc = {ecutwfc}")
    L.append(f"  ecutrho = {ecutrho}")
    L.append("  occupations = 'smearing'")
    L.append("  smearing    = 'mv'")
    L.append("  degauss     = 0.01")
    L.append("/")
    L.append("&ELECTRONS")
    L.append("  conv_thr    = 1.0d-8")
    L.append("  mixing_beta = 0.3")
    L.append("  electron_maxstep = 200")
    L.append("/")
    L.append("&IONS")
    L.append("  ion_dynamics = 'bfgs'")
    L.append("/")
    L.append("ATOMIC_SPECIES")
    # LIGHT pseudopotentials: Ta 4f and Se 3d in the core (z = 13 and 6, vs 27
    # and 16). 325 electrons instead of 767 for this 39-atom cell -- roughly 5x
    # cheaper, which is what makes the relaxation finish. Standard practice for
    # a 5d metal; the t2g states at E_F are unaffected.
    L.append("  Ta 180.94788 Ta.pbe-spn-rrkjus_psl.1.0.0.UPF")
    L.append("  Se  78.97100 Se.pbe-n-rrkjus_psl.1.0.0.UPF")
    L.append("")
    L.append("CELL_PARAMETERS angstrom")
    L.append(f"  {A1[0]:12.6f} {A1[1]:12.6f} {0.0:12.6f}")
    L.append(f"  {A2[0]:12.6f} {A2[1]:12.6f} {0.0:12.6f}")
    L.append(f"  {0.0:12.6f} {0.0:12.6f} {CZ:12.6f}")
    L.append("")
    L.append("ATOMIC_POSITIONS angstrom")
    for s, x, y, z in atoms:
        L.append(f"  {s:2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    L.append("")
    L.append("K_POINTS automatic")
    L.append(f"  {nk} {nk} 1 0 0 0")
    return "\n".join(L)+"\n"


if __name__ == "__main__":
    atoms, shell, d, ta, ta_d = build()
    print(f"supercell vectors (Ang):\n  A1 = {np.round(A1,4)}  |A1| = "
          f"{np.linalg.norm(A1):.4f}  (sqrt13*a = {np.sqrt(13)*A:.4f})")
    print(f"  A2 = {np.round(A2,4)}  |A2| = {np.linalg.norm(A2):.4f}")
    print(f"atoms: {len(atoms)}  ({sum(1 for x in atoms if x[0]=='Ta')} Ta, "
          f"{sum(1 for x in atoms if x[0]=='Se')} Se)")
    print(f"shells: centre {(shell==0).sum()}, inner {(shell==1).sum()}, "
          f"outer {(shell==2).sum()}")
    dd = np.array([np.linalg.norm(min_image(p-ta_d[0])) for p in ta_d])
    print("\nTa-Ta distance from cluster centre (Ang):")
    for s, nm in [(1, "inner"), (2, "outer")]:
        print(f"  {nm}: ideal {d[shell==s].mean():.4f} -> seeded "
              f"{dd[shell==s].mean():.4f}  (contraction "
              f"{d[shell==s].mean()-dd[shell==s].mean():.3f} A)")
    open("sd_relax.in.template", "w").write(qe_input(atoms))
    print("\nwrote sd_relax.in.template")
