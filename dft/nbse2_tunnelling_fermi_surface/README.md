# Fermi surface of monolayer 1H-NbSe2 seen by a planar tunnel junction

This folder holds the inputs, the results and the scripts of the density functional theory
(DFT) calculation of monolayer 1H-NbSe2 in the appendix of the paper "Learning Fermi surfaces
from quasiparticle interference with conditional generative diffusion models". It gives the
appendix figure of the Fermi surface seen by the tip, `figA_nbse2_tunnelling.pdf`. The full
reference of the paper is in the README at the root of this repository.

## What we compute

The question is which part of the Fermi surface a tunnel junction actually sees. A Bloch
state with in-plane momentum k decays into the vacuum as exp(-κz), with
κ² = 2(V0 - E) + |k + G|² in atomic units. As a result, a pocket at large in-plane momentum
reaches the tip much more weakly than a pocket at the zone center.

We take a planar tip at the height z_t above the layer and an exit plane below it. Both planes
are invariant under the lateral translations, so the in-plane momentum is conserved. The
transmission

    T(E) = ∫_tip d²r ∫_exit d²r' |G(r, r'; E)|²

then becomes a sum over k of the momentum-resolved transmission

    W(k, E) = Σ_nm g_nk g_mk G^t_mn(k) G^e_nm(k),

where g_nk² = δ_η(E - ε_nk) selects the Bloch states at the energy E with a broadening η, and
G^t and G^e are the overlap (Gram) matrices of the states on the tip plane and on the exit
plane. When both overlaps are replaced by the identity, W reduces to the momentum-resolved
spectral function A(k, E) = Σ_n δ_η(E - ε_nk), meaning that A(k, E_F) is the Fermi surface
without the tip. One run gives both maps on the same k-mesh and from the same eigenvalues.
The derivation, the implementation and the numerical checks are in `elkpy_task9007.md`.

Without the tip, the Fermi surface has a hole pocket at Γ and pockets at K and K', and the K
pockets carry 69.8% of the spectral weight at the Fermi level. In the transmission they carry
8.4%, since their states decay faster into the vacuum. So the tip mostly probes the pocket at
Γ. In the paper this is the effect that the tip model of the quasiparticle interference (QPI)
simulations accounts for.

## Settings

- Code: the all-electron full-potential LAPW code Elk 11.0.2, with the patches of elkpy. The
  tunnelling quantity is elkpy's task 9007 (patch `0025-tunnelling-fermi-surface.patch`).
- Structure: one 1H layer cut from the bulk 2H-NbSe2 structure of the Crystallography Open
  Database, entry 1539310 (`nbse2_cod_1539310.cif`), with a = 3.442 Å and the Se planes
  1.68 Å above and below the Nb plane. No relaxation.
- Cell: hexagonal, with a height of 18 Å, so roughly 14.6 Å of vacuum. The layer sits at
  the middle of the cell.
- Functional: PBE (`xctype=20`), spinless (`spinpol=.false.`), without spin-orbit coupling.
  Note that a spin-polarized PBE calculation of the monolayer develops a spurious moment,
  which would change the Fermi surface, so we keep it spinless.
- Basis: `rgkmax=7`, with the default Elk species files. Elk reduces the muffin-tin radii to
  2.531 bohr (Nb) and 2.336 bohr (Se).
- Self-consistent loop: 12x12x1 k-mesh, Fermi-Dirac smearing of width 0.001 Ha, `tshift=.false.`
  (Elk must not move the origin, since the plane heights are given in the original frame).
  It converges in 16 iterations to an RMS change of the potential below 1e-6, with
  E_F = -0.054634 Ha and a total energy of -8681.02783 Ha.
- Tunnelling step: a fresh, unreduced 54x54 k-mesh (2916 points, a multiple of 3 so that K
  is on the mesh), tip plane and exit plane 3.5 Å from the outer Se layers (fractional
  heights 0.787778 and 0.212222 along the cell axis), energy window of ±0.024 Ha around E_F.
- Broadening: the maps are evaluated at E_F with a broadening η = 0.003 Ha, applied when the
  export is read, so it can be changed without rerunning Elk.

The height of 3.5 Å is a choice with a reason. The plane-wave part of the LAPW basis sets a
floor on how small a vacuum tail can be resolved, and the K states reach this floor first.
The notebook sweeps the tip height from 1.5 to 6.5 Å at fixed `rgkmax`, and both the Γ and the
K weights decay exponentially only up to roughly 3.5 Å. Above it the K weight flattens, and a
Γ/K contrast read there is a property of the basis and not of the material. The table and the
discussion are in `elkpy_task9007.md`, section "The one thing that will silently mislead you".
A larger `rgkmax` moves the floor further out.

## Files

- `README.md`: this file.
- `nbse2_cod_1539310.cif`: the bulk structure, as downloaded from the Crystallography Open
  Database.
- `tunnelling_fermi_surface.ipynb`: the notebook that builds the layer, runs Elk through
  elkpy, sweeps the tip height and computes both Fermi surfaces, with its outputs. It
  writes its own run to `elk_rerun/`, so it never overwrites the archived run.
- `notebook_plots/`: the three plots of the notebook. `output_1.png` gives the Γ and K
  weights against the tip height, `output_2.png` the two Fermi surfaces in the first
  Brillouin zone, and `output_3.png` their ratio against |k|.
- `elk_run/`: the archived self-consistent run (`elk.in` and the text outputs of Elk, with
  `INFO.OUT` as the main log), and `STATE.OUT`, the converged density.
- `elk_run/fermitunnel/`: the tunnelling step (`elk.in` with tasks 1 and 9007 and the
  `elkpy_fermitunnel_*` blocks), and `ELKPY_FERMITUNNEL.OUT`, the export with the eigenvalues
  and both overlap matrices at every k-point. All the numbers and maps above come from this
  file.
- `fig_tunnelling_fs.py`: draws the appendix figure from `ELKPY_FERMITUNNEL.OUT` and prints
  the K shares of the two maps. It needs elkpy for the parser only, and no Elk run.
- `figA_nbse2_tunnelling.pdf`, `figA_nbse2_tunnelling.png`: the appendix figure. Panel (a) is
  the junction, panel (b) A(k, E_F) and panel (c) W(k, E_F), both on |kx|, |ky| ≤ 0.6|G| and
  normalized to their maximum.
- `schematic/junction.py`, `schematic/junction.png`: the Blender script of panel (a) and its
  render, which the figure script reads.
- `elkpy_task9007.md`: section 35 of `docs/design.md` of elkpy at the pinned commit, which
  describes task 9007, its derivation and its checks.

The eigenvector files of Elk (`EVECFV.OUT`, `EVECSV.OUT`) are not included. They are large,
binary, and recomputed by any run. `STATE.OUT` is an unformatted Fortran file written by a
gfortran build on x86-64, so in practice it is read back only by a build of the same kind.

## Software

The modified Elk is distributed with elkpy, <https://github.com/joselado/elkpy>. We used the
commit `476d7ed0309d31cc5a134b9d8ece012e5c3a2802`. elkpy contains the unmodified Elk 11.0.2
source in `vendor/elk/` and its own changes as patches in `patches/`, which `build_elk.sh`
applies in a separate build folder. Elk needs a Fortran compiler, BLAS and LAPACK, and FFTW3
(on Debian and Ubuntu, `gfortran libopenblas-dev libfftw3-dev`). The Python side needs numpy,
matplotlib and ase, and jupyter for the notebook.

```
git clone https://github.com/joselado/elkpy.git
cd elkpy
git checkout 476d7ed0309d31cc5a134b9d8ece012e5c3a2802
./build_elk.sh
python3 -m pip install -e ".[ase]"
```

## Reproducing the results

There are three levels, from seconds to roughly half an hour.

The first one redraws the appendix figure from the archived export, without Elk. Run from
this folder

```
python3 fig_tunnelling_fs.py
```

which prints the share of the K pockets, 69.8% for A(k, E_F) and 8.4% for W(k, E_F), and
writes `figA_nbse2_tunnelling.pdf` and `.png` here. Only the parser of elkpy is used, so
the Elk build is not needed for this step.

The second one recomputes the tunnelling step from the archived density, with Elk alone. In
both `elk.in` files, `sppath` holds the placeholder `'<elkpy>/vendor/elk/species/'`, which
has to point to the species folder of your elkpy checkout. Then

```
cp -r elk_run/fermitunnel step2 && cp elk_run/STATE.OUT step2/
cd step2 && <elkpy>/build/elk/src/elk
```

Task 1 restarts the self-consistent loop from `STATE.OUT`, which takes two iterations, and
task 9007 writes a new `ELKPY_FERMITUNNEL.OUT`. Point the figure script at it to get the same
maps. On 4 threads this step takes about 9 min.

The third one is the notebook, which repeats everything from the CIF file. Open
`tunnelling_fermi_surface.ipynb` from this folder with elkpy installed and run all the cells.
It runs the self-consistent loop (about 5 min of CPU time), six short tunnelling runs on a
12x12 mesh for the height sweep, and the final run on the 54x54 mesh (under 10 min). The last
cell prints the two K shares. The whole notebook took 28 min, since elkpy runs Elk on one
thread by default.

As a reference, we checked the last two levels from a fresh build of the pinned commit. The
notebook gives the archived `ELKPY_FERMITUNNEL.OUT` again, and both maps agree with the
archived ones exactly. The restart of the second level gives maps that differ from the
archived ones by at most 4e-11 relative to their maximum. With another compiler or another
BLAS library, expect differences in the last digits and the same two K shares.

## Sources

- Elk: J. K. Dewhurst, S. Sharma, L. Nordström, F. Cricchio, O. Grånäs and E. K. U. Gross,
  The Elk Code, <https://elk.sourceforge.io>.
- elkpy: J. L. Lado, a Python interface to a modified version of Elk,
  <https://github.com/joselado/elkpy>.
- PBE: J. P. Perdew, K. Burke and M. Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996).
- Structure: K. Selte and A. Kjekshus, Acta Chem. Scand. 18, 697 (1964), through the
  Crystallography Open Database, entry 1539310, <https://www.crystallography.net/cod/1539310.html>.
