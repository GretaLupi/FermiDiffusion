#!/usr/bin/env python3
"""Build the post-relaxation QE inputs from a finished SD relaxation.

Reads the relaxed geometry out of sd_relax.out and emits, in the run directory:

    sd_scf.in     scf on the relaxed Star-of-David cell
    sd_bands.in   bands along Gamma-M-K-Gamma of the SD Brillouin zone
    sd_nscf.in    uniform Gamma-centred grid, nosym/noinv, ready for Wannier90
    sd_ideal.in   scf on the UNdistorted cell -- the energy control that tells us
                  whether the star is actually the lower-energy state

Runs on the cluster with no arguments, so the whole chain can proceed while the
user's machine is asleep. Deliberately stops short of Wannierisation: choosing
the disentanglement windows needs a look at the band structure first.

NOTE ON FILLING. 13 Ta contribute 13 d electrons per cell and the cell carries
325 electrons in total -- an odd number. Non-magnetic PBE therefore *must* give
a metal with a half-filled band (number 163) at E_F. That is the expected and
correct result: only U / magnetism can open the Mott gap. A gap here would mean
something is wrong.
"""
import os
import re
import sys

NELEC = 325
NBND = 200            # ~37 empty bands above the half-filled one (#163)
HALF_FILLED = NELEC // 2 + 1


def read_cell(path):
    """CELL_PARAMETERS block from the relax input, kept verbatim."""
    txt = open(path).read().splitlines()
    for i, ln in enumerate(txt):
        if ln.strip().upper().startswith("CELL_PARAMETERS"):
            return [txt[i + k] for k in range(1, 4)]
    sys.exit(f"no CELL_PARAMETERS in {path}")


def read_species(path):
    txt = open(path).read().splitlines()
    for i, ln in enumerate(txt):
        if ln.strip().upper().startswith("ATOMIC_SPECIES"):
            return [txt[i + k] for k in range(1, 3)]
    sys.exit(f"no ATOMIC_SPECIES in {path}")


def read_positions(path, tag):
    """ATOMIC_POSITIONS block. tag='first' for the seeded input geometry,
    tag='final' for the relaxed one inside Begin/End final coordinates."""
    lines = open(path).read().splitlines()
    if tag == "final":
        idx = [i for i, l in enumerate(lines) if "Begin final coordinates" in l]
        if not idx:
            sys.exit("relaxation never wrote 'Begin final coordinates' -- "
                     "it did not converge; rerun or restart from the last "
                     "ATOMIC_POSITIONS block")
        lines = lines[idx[-1]:]
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith("ATOMIC_POSITIONS"):
            start = i + 1
            break
    if start is None:
        sys.exit(f"no ATOMIC_POSITIONS ({tag}) in {path}")
    out = []
    for ln in lines[start:]:
        p = ln.split()
        if len(p) == 4 and p[0] in ("Ta", "Se"):
            out.append(f"  {p[0]:2s} {float(p[1]):12.6f} "
                       f"{float(p[2]):12.6f} {float(p[3]):12.6f}")
        elif out:
            break
    if len(out) != 39:
        sys.exit(f"expected 39 atoms, parsed {len(out)} from {path} ({tag})")
    return out


def block(calc, cell, species, pos, kpoints, pseudo, ecutwfc, ecutrho,
          nbnd=None, extra_system=(), prefix="sd"):
    L = ["&CONTROL",
         f"  calculation  = '{calc}'",
         f"  prefix       = '{prefix}'",
         "  outdir       = './out'",
         f"  pseudo_dir   = '{pseudo}'",
         "  verbosity    = 'high'",
         "  tprnfor      = .true.",
         "/",
         "&SYSTEM",
         "  ibrav = 0",
         "  nat   = 39",
         "  ntyp  = 2",
         f"  ecutwfc = {ecutwfc}",
         f"  ecutrho = {ecutrho}",
         "  occupations = 'smearing'",
         "  smearing    = 'mv'",
         "  degauss     = 0.01"]
    if nbnd:
        L.append(f"  nbnd = {nbnd}")
    L.extend(f"  {e}" for e in extra_system)
    L += ["/",
          "&ELECTRONS",
          "  conv_thr    = 1.0d-8",
          "  mixing_beta = 0.3",
          "  electron_maxstep = 200",
          "/",
          "ATOMIC_SPECIES"] + species + [""]
    L += ["CELL_PARAMETERS angstrom"] + cell + [""]
    L += ["ATOMIC_POSITIONS angstrom"] + pos + [""]
    L += kpoints
    return "\n".join(L) + "\n"


def main():
    run = os.environ.get("WORK", ".")
    relax_in = os.path.join(run, "sd_relax.in")
    relax_out = os.path.join(run, "sd_relax.out")
    pseudo = os.environ.get("PSEUDO", "/scratch/work/moustaa1/tase2/pseudo")
    ecutwfc = os.environ.get("ECUTWFC", "50")
    ecutrho = os.environ.get("ECUTRHO", "400")
    nk = os.environ.get("NK", "3")

    cell = read_cell(relax_in)
    species = read_species(relax_in)
    relaxed = read_positions(relax_out, "final")
    ideal = read_positions(relax_in, "first")

    kauto = ["K_POINTS automatic", f"  {nk} {nk} 1 0 0 0"]

    # Gamma-M-K-Gamma of the hexagonal SD zone. A1,A2 sit at 120 deg, so the
    # reciprocal vectors are at 60 deg and K = (1/3,1/3) in crystal coords.
    kpath = ["K_POINTS crystal_b", "4",
             "  0.000000 0.000000 0.000000 30",
             "  0.500000 0.000000 0.000000 18",
             "  0.333333 0.333333 0.000000 30",
             "  0.000000 0.000000 0.000000 1"]

    nscf_grid = int(os.environ.get("NSCFK", "6"))
    knscf = ["K_POINTS crystal", str(nscf_grid * nscf_grid)]
    for i in range(nscf_grid):
        for j in range(nscf_grid):
            knscf.append(f"  {i/nscf_grid:.8f} {j/nscf_grid:.8f} 0.00000000 "
                         f"{1.0/(nscf_grid*nscf_grid):.8f}")

    out = {
        "sd_scf.in": block("scf", cell, species, relaxed, kauto, pseudo,
                           ecutwfc, ecutrho, nbnd=NBND),
        "sd_bands.in": block("bands", cell, species, relaxed, kpath, pseudo,
                             ecutwfc, ecutrho, nbnd=NBND),
        "sd_nscf.in": block("nscf", cell, species, relaxed, knscf, pseudo,
                            ecutwfc, ecutrho, nbnd=NBND,
                            extra_system=("nosym = .true.", "noinv = .true.")),
        # separate prefix so the control run cannot overwrite the SD charge density
        "sd_ideal.in": block("scf", cell, species, ideal, kauto, pseudo,
                             ecutwfc, ecutrho, nbnd=NBND, prefix="ideal"),
    }
    for name, txt in out.items():
        open(os.path.join(run, name), "w").write(txt)
        print(f"wrote {name}")
    print(f"\nhalf-filled band is number {HALF_FILLED} "
          f"({NELEC} electrons, odd -> PBE must be metallic)")


if __name__ == "__main__":
    main()
