#!/usr/bin/env python3
"""Refined SCF/bands/NSCF plus a Wannier90 setup for the Star-of-David band.

WHY A REFINED RUN. The first pass used degauss = 0.01 Ry (136 meV) on a 3x3x1
mesh. Those settings are fine for relaxing a structure -- forces are insensitive
-- but the band that matters here is only ~16 meV wide, so the smearing was 8.6x
the bandwidth and the occupations were essentially flat across the whole band.
Any hopping extracted from that is noise. Here: degauss = 0.001 Ry on a 12x12x1
mesh for the density, and an 8x8x1 uniform mesh for Wannierisation.

WHY WANNIERISATION IS EASY HERE. Band 163 came out isolated -- 110 meV below,
422 meV above -- so num_bands = num_wann = 1 and there is no disentanglement at
all. One s-like projection on the cluster centre (Ta0, at the origin, whose six
neighbours all sit at exactly 3.2496 A) is the whole model.
"""
import os
import sys

NBND_BANDS = 200        # keep context around E_F for the band plot
NBND_NSCF = 170         # only need through band 163 for Wannier
TARGET = 163            # the half-filled Star-of-David band
NSCFK = 8               # uniform mesh for Wannier90


def read_block(path, key, n=None, stop_blank=True):
    lines = open(path).read().splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith(key):
            if n:
                return [lines[i + k] for k in range(1, n + 1)]
            out = []
            for s in lines[i + 1:]:
                if not s.strip() and stop_blank:
                    break
                out.append(s)
            return out
    sys.exit(f"no {key} in {path}")


def read_final_positions(path):
    lines = open(path).read().splitlines()
    idx = [i for i, l in enumerate(lines) if "Begin final coordinates" in l]
    if not idx:
        sys.exit("no final coordinates in " + path)
    lines = lines[idx[-1]:]
    start = next(i for i, l in enumerate(lines)
                 if l.strip().upper().startswith("ATOMIC_POSITIONS")) + 1
    out = []
    for ln in lines[start:]:
        p = ln.split()
        if len(p) == 4 and p[0] in ("Ta", "Se"):
            out.append((p[0], float(p[1]), float(p[2]), float(p[3])))
        elif out:
            break
    assert len(out) == 39, len(out)
    return out


def pw_input(calc, cell, pos, kpoints, pseudo, ecutwfc, ecutrho, degauss,
             nbnd, extra=(), prefix="sd", control_extra=()):
    L = ["&CONTROL", f"  calculation  = '{calc}'", f"  prefix       = '{prefix}'",
         "  outdir       = './out'", f"  pseudo_dir   = '{pseudo}'",
         "  verbosity    = 'high'"]
    L += [f"  {e}" for e in control_extra]
    L += ["/",
         "&SYSTEM", "  ibrav = 0", "  nat   = 39", "  ntyp  = 2",
         f"  ecutwfc = {ecutwfc}", f"  ecutrho = {ecutrho}",
         "  occupations = 'smearing'", "  smearing    = 'mv'",
         f"  degauss     = {degauss}", f"  nbnd = {nbnd}"]
    L += [f"  {e}" for e in extra]
    L += ["/", "&ELECTRONS", "  conv_thr    = 1.0d-10", "  mixing_beta = 0.3",
          "  electron_maxstep = 300", "/",
          "ATOMIC_SPECIES",
          "  Ta 180.94788 Ta.pbe-spn-rrkjus_psl.1.0.0.UPF",
          "  Se  78.97100 Se.pbe-n-rrkjus_psl.1.0.0.UPF", "",
          "CELL_PARAMETERS angstrom"] + cell + ["", "ATOMIC_POSITIONS angstrom"]
    L += [f"  {s:2s} {x:12.6f} {y:12.6f} {z:12.6f}" for s, x, y, z in pos]
    L += [""] + kpoints
    return "\n".join(L) + "\n"


def uniform_kpoints(n):
    """Fractional mesh, first index slowest -- matches Wannier90's mp_grid order."""
    return [(i / n, j / n, 0.0) for i in range(n) for j in range(n)]


def win_file(cell, pos, n, nbnd_nscf):
    kp = uniform_kpoints(n)
    L = ["! Single isolated Star-of-David band -- no disentanglement needed.",
         f"num_wann  = 1",
         f"num_bands = 1",
         # everything except the target band; after exclusion it becomes band 1
         f"exclude_bands = 1-{TARGET-1}, {TARGET+1}-{nbnd_nscf}",
         "",
         "! b-vector shells of this hexagonal cell are split by floating-point",
         "! noise in the 7th digit; the default tolerance rejects them.",
         "kmesh_tol = 0.001",
         "",
         "num_iter        = 1000",
         "conv_window     = 5",
         "conv_tol        = 1.0e-12",
         "write_hr        = .true.",
         "write_xyz       = .true.",
         "bands_plot      = .true.",
         "",
         "begin kpoint_path",
         "G 0.0 0.0 0.0  M 0.5 0.0 0.0",
         "M 0.5 0.0 0.0  K 0.3333333 0.3333333 0.0",
         "K 0.3333333 0.3333333 0.0  G 0.0 0.0 0.0",
         "end kpoint_path",
         "",
         "begin unit_cell_cart",
         "Ang"] + cell + ["end unit_cell_cart", "", "begin atoms_cart", "Ang"]
    L += [f"{s:2s} {x:12.6f} {y:12.6f} {z:12.6f}" for s, x, y, z in pos]
    L += ["end atoms_cart", "",
          "! The cluster-centre Ta sits at the origin and the Star-of-David",
          "! orbital is a1g-like about it. But it is spread over all 13 Ta --",
          "! Omega_I = 22-23 Ang^2 means an rms radius near 4.8 Ang -- so a",
          "! default s projection (zona = 1, decaying over ~1 Ang) barely",
          "! overlaps it. That is why the 8x8 run started from a spread of 580",
          "! Ang^2 and never recovered. zona = 0.2 matches the cluster size.",
          "begin projections",
          "f=0.0,0.0,0.0:s:zona=0.2",
          "end projections", "",
          f"mp_grid = {n} {n} 1", "", "begin kpoints"]
    L += [f"  {a:.8f} {b:.8f} {c:.8f}" for a, b, c in kp]
    L += ["end kpoints", ""]
    return "\n".join(L)


def main():
    run = os.environ.get("WORK", ".")
    pseudo = os.environ.get("PSEUDO", "/scratch/work/moustaa1/tase2/pseudo")
    ecutwfc = os.environ.get("ECUTWFC", "50")
    ecutrho = os.environ.get("ECUTRHO", "400")
    degauss = os.environ.get("DEGAUSS", "0.001")
    nkscf = int(os.environ.get("NKSCF", "12"))
    n = int(os.environ.get("NSCFK", str(NSCFK)))

    cell = read_block(os.path.join(run, "sd_relax.in"), "CELL_PARAMETERS", n=3)
    pos = read_final_positions(os.path.join(run, "sd_relax.out"))

    kauto = ["K_POINTS automatic", f"  {nkscf} {nkscf} 1 0 0 0"]
    kpath = ["K_POINTS crystal_b", "4",
             "  0.000000 0.000000 0.000000 30",
             "  0.500000 0.000000 0.000000 18",
             "  0.333333 0.333333 0.000000 30",
             "  0.000000 0.000000 0.000000 1"]
    kp = uniform_kpoints(n)
    knscf = ["K_POINTS crystal", str(len(kp))] + \
            [f"  {a:.8f} {b:.8f} {c:.8f} {1.0/len(kp):.8f}" for a, b, c in kp]

    out = {
        "sd_scf2.in": pw_input("scf", cell, pos, kauto, pseudo, ecutwfc,
                               ecutrho, degauss, NBND_BANDS),
        "sd_bands2.in": pw_input("bands", cell, pos, kpath, pseudo, ecutwfc,
                                 ecutrho, degauss, NBND_BANDS),
        # NOTE: do NOT set disk_io='low' here. It holds the wavefunctions in RAM
        # instead of writing them, and at 144 k-points QE estimated 56 GB against
        # a 48 GB allocation -- the 12x12 attempt was OOM-killed at k-point 28.
        # The default writes to disk, which is correct now that scratch is clear.
        "sd_nscf2.in": pw_input("nscf", cell, pos, knscf, pseudo, ecutwfc,
                                ecutrho, degauss, NBND_NSCF,
                                extra=("nosym = .true.", "noinv = .true.")),

        # Eigenvalues on the SAME uniform mesh, for hoppings WITHOUT wannier90.
        # For a single isolated band H(k) = E(k) is gauge-invariant, so t(R) is
        # just the Fourier transform of the band -- no Wannier gauge required.
        # disk_io='nowf' skips wavefunction output entirely, which is what makes
        # a dense mesh affordable: no 44 GB of wfc files, no OOM.
        "sd_ekq.in": pw_input("bands", cell, pos, knscf, pseudo, ecutwfc,
                              ecutrho, degauss, TARGET + 2,
                              extra=("nosym = .true.", "noinv = .true."),
                              control_extra=("disk_io = 'nowf'",)),
        "sd.win": win_file(cell, pos, n, NBND_NSCF),
        "sd.pw2wan.in": ("&inputpp\n  outdir     = './out'\n"
                         "  prefix     = 'sd'\n  seedname   = 'sd'\n"
                         "  write_mmn  = .true.\n  write_amn  = .true.\n"
                         "  write_unk  = .false.\n/\n"),
    }
    for name, txt in out.items():
        open(os.path.join(run, name), "w").write(txt)
        print(f"  wrote {name}")
    print(f"\n  scf mesh {nkscf}x{nkscf}x1, degauss {degauss} Ry "
          f"({float(degauss)*13605.7:.1f} meV)")
    print(f"  wannier mesh {n}x{n}x1 = {len(kp)} k-points, "
          f"target band {TARGET}, num_wann = 1")


if __name__ == "__main__":
    main()
