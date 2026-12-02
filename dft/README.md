# DFT calculations

- The chiral 1T-TaSe2 model, below (Quantum ESPRESSO).
- The Fermi surface of monolayer 1H-NbSe2 seen by a planar tunnel junction (Elk, App. A):
  `nbse2_tunnelling_fermi_surface/`, with its own README.

## DFT behind the chiral TaSe2 model

Quantum ESPRESSO, PBE, pslibrary ultrasoft pseudopotentials, no spin-orbit
coupling: the relaxed √13 × √13 star-of-David cell of monolayer 1T-TaSe₂.
The band at the Fermi level is isolated, so for this single band H(k) = E(k)
and its Fourier transform on the 12 × 12 k-mesh gives t(R) directly, without a
Wannier gauge (`src/fermidiffusion/tase2/data/chiral_tR_12x12.npy`).

| Step | Files |
|---|---|
| Seed the star-of-David distortion, write the relax input | `analysis/build_sd_cell.py` → `inputs/sd_relax.in.template` |
| Relax | `inputs/run_sd_relax.slurm` → `results/sd_relax.out` |
| Check that the star formed | `analysis/check_star.py` |
| SCF and bands of the relaxed cell | `analysis/make_sd_post_inputs.py`, `inputs/run_sd_post.slurm` |
| Refined SCF and bands (inputs from `analysis/make_sd_wann_inputs.py`) | `inputs/run_sd_wann.slurm` → `results/sd_scf2.out`, `results/sd_bands2.out` |
| Band on the uniform 12 × 12 mesh, from that SCF | `inputs/run_sd_ekq.slurm` → `results/sd_ekq.out` |
| Undistorted reference cell (CDW condensation energy) | `inputs/sd_undist.in`, `inputs/run_sd_undist.slurm` |
| Fourier transform of the band at E_F into t(R) | `analysis/ekq_to_tR.py` → `src/fermidiffusion/tase2/data/chiral_tR_12x12.npy` |
| Parse QE band output | `analysis/parse_bands.py` |

`run_sd_wann.slurm` goes on to a Wannier90 fit, which was abandoned in favour
of the direct Fourier transform; only its SCF and bands steps are used. The
Slurm scripts contain the paths of the original run on Triton.
`analysis/ekq_to_tR.py` reproduces the stored t(R) exactly (checked by
`tests/test_physics.py`); `--write` regenerates it.
