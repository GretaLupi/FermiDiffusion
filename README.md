# FermiDiffusion

Code and results for *Learning Fermi surfaces from quasiparticle interference
with conditional generative diffusion models* by G. Lupi, K. Vesala, A. Moustaj,
Z. Wang, S. C. Ganguli, A. O. Fumega, P. Liljeroth and J. L. Lado,
[arXiv:2612.24484](https://arxiv.org/abs/2612.24484).

A conditional denoising diffusion model is trained on simulated pairs of
quasiparticle-interference (QPI) maps and Fermi surfaces. For a given QPI map it
draws an ensemble of candidate Fermi surfaces. The repository covers three model
families and the application to measured QPI of 1H-NbSe₂ and 1T-TaSe₂:

- a single-band square lattice with t′ and t″ of both signs, in mirror pairs
  (t′, t″) and (−t′, −t″) whose QPI maps at E and −E are the same, so that every
  map has two valid Fermi surfaces (run `square_mirrored`);
- monolayer 1H-NbSe₂ with its 3×3 charge-density wave, with the QPI seen by the
  tip of the microscope at a random height (run `nbse2_tip`);
- monolayer 1T-TaSe₂ in the star-of-David phase with a chiral band from DFT
  (run `tase2_chiral`), with a test of the energy resolution
  (`results/tase2_chiral/broadening`).

Every number and figure of the paper can be recomputed on a CPU from the records
in this repository. Sampling or retraining the networks needs a GPU and the
trained weights ([Weights and data](#weights-and-data)).

**Names in the paper and in the code.** The code, the stored records and the
figures that are not in the paper keep the earlier names of the two validation
metrics:

| In the code and the records | In the paper |
|---|---|
| MaxMetric, `maxmetric`, MM | inverse average symmetric surface distance (IASSD), $\mathcal{D}$ |
| round trip, `roundtrip`, the Pearson `r` between two QPI maps | QPI fidelity, $\mathcal{F}$ |

## Installation

```bash
git clone https://github.com/GretaLupi/FermiDiffusion.git
cd FermiDiffusion
pip install -e ".[test]"            # add ",verify" for the optional pyqula cross-check, ",figures" for Fig. 7
```

Python ≥ 3.10 and PyTorch ≥ 2.2. The package pins `diffusers==0.32.2`, since
the checkpoints are state dicts of that U-Net implementation. pymupdf (extra
`figures`) is used only by `scripts/paper/fig7_tase2.py`, which stacks the PDFs
of Fig. 7.

## Layout

```
src/fermidiffusion/        the package
  model.py                 DDPM, QPI encoder, U-Net wrapper, sampler
  data.py, train.py        datasets, scaling and augmentation; training
  benchmark.py, metrics.py test-set sampling versus QPI noise; MaxMetric (the paper's IASSD)
  square_lattice.py        square-lattice model, exact T-matrix QPI
  square_mirrored.py       the mirrored square-lattice family: dataset, benchmark, round trip, baselines
  square_roundtrip.py      round trip for the square lattice
  nbse2/                   1H-NbSe2: band and 3x3 CDW, T-matrix QPI, dataset, measured inputs, round trip;
                           tip.py: the QPI seen through the tip, its dataset, benchmark by height and round trip
  tase2/                   1T-TaSe2: star-of-David lattice, chiral and 12-shell models, T-matrix QPI,
                           dataset, measured inputs, round trip, energy-resolution test (broadening.py);
                           data/ holds the hoppings
  nanonis.py, createc.py   readers for the raw measured grids
  grids.py                 cleaning of the measured grids into QPI maps
  experiment.py            posterior sampling for measured inputs
  topology.py              clustering of the draws and distance of measured maps from the training set
configs/dcond64.json       network and training settings of the paper (dcond256.json: a wider variant)
scripts/pipeline.py        one stage of a run (dataset, train, benchmark, inputs, posterior, roundtrip, ...)
scripts/submit_triton.py   all stages of a run as a chain of Slurm jobs
scripts/link_weights.py    links the trained checkpoints into a run
scripts/paper/             statistics, controls and figures of the paper
scripts/mirrored/          Slurm chain, figures and numbers of the square-lattice run
scripts/nbse2_tip/         Slurm chain, records, figures and numbers of the NbSe2 run
scripts/tase2_eta/         Slurm stage of the 1T-TaSe2 energy-resolution test
results/square_mirrored/   square-lattice run, with the deterministic baselines and the degeneracy set
results/nbse2_tip/         1H-NbSe2 run, with the benchmark by tip height and the inference on the measured grid
results/nbse2_tip4/        record of the NbSe2 retraining with two more maps per sample (App. C), not adopted
results/tase2_chiral/      1T-TaSe2 run (chiral model), with the inference on the measured grid and
                           the energy-resolution test in broadening/
results/paper/             statistics, controls and cut energies of the appendices
figures/                   the figures of the paper (see the table below)
data/                      descriptions of the measured grids (the raw files are not in git)
dft/                       DFT calculation behind the chiral TaSe2 model, and the Elk calculation
                           of the NbSe2 Fermi surface seen by the tip in nbse2_tunnelling_fermi_surface/
                           (nbse2_elk/: its two maps as drawn in the paper's figure)
tests/                     tests
```

Each run in `results/` has the same structure:

```
dataset/{train,validation,test}.npz   paired QPI maps and Fermi surfaces
dataset/dataset.json                  sizes, Hamiltonians, SHA256 and dataset checks
dcond64/training_history.json         loss curves and the selected epoch
dcond64/benchmark/                    300 test draws per noise level (QPIs, targets, predictions,
                                      MaxMetric), summary.json, round-trip examples
dcond64/roundtrip.json                round trip on the test set and the measured inputs
dcond64/experiment/c6sym/             NbSe2 and TaSe2: posterior draws for the measured inputs,
                                      their clustering and distance from the training set
experiment/                           NbSe2 and TaSe2: model inputs from the measured grid, VAE
weights.json                          file names, sizes and SHA256 of the trained checkpoints
provenance/                           one record per stage of the published run
paper_numbers.json                    square lattice and NbSe2: every number the paper quotes for the run
```

Files above GitHub's size limit are listed with their SHA256 in
`results/square_mirrored/ff_shared_only.json`,
`results/tase2_chiral/broadening/ff_shared_only.json`,
`results/tase2_chiral/posteriors.json` and `results/nbse2_tip4/not_in_git.json`
(see [Weights and data](#weights-and-data)).

## Reproducing the paper

From the stored records, on a CPU in about ten minutes:

```bash
pytest tests                                # see Tests below
python scripts/paper/statistics.py          # -> results/paper/statistics.json (square lattice, TaSe2; needs
                                            #    the square-lattice train split from Zenodo, ~8 min)
python scripts/paper/controls.py score      # -> results/paper/controls.json
python scripts/mirrored/paper_numbers.py    # -> results/square_mirrored/paper_numbers.json
python scripts/nbse2_tip/paper_numbers.py   # -> results/nbse2_tip/paper_numbers.json
python scripts/paper/fig2_training.py       # -> figures/paper/fig2_training (PDF and PNG need Inkscape)
python scripts/paper/paper_figures.py       # -> figures/paper/fig3_square_lattice, fig5_tase2, figA_tase2_experiment
python scripts/nbse2_tip/paper_figures.py   # -> figures/nbse2_tip/paper/: Figs. 4 and 6, NbSe2 appendix figures
python scripts/paper/figures.py             # -> figures/appendix/figA_{models,training,examples,controls,experiment}
python scripts/mirrored/figures.py --only fig3 degeneracy   # -> figures/appendix/figA_baselines
python scripts/paper/broadening_figure.py   # -> figures/appendix/figA_tase2_broadening (needs the files on Zenodo)
python scripts/paper/fig7_tase2.py          # -> figures/paper/fig7_tase2: figA_tase2_experiment over the energy-resolution
                                            #    test (needs the files on Zenodo and the extra "figures")
python scripts/paper/elk_figure.py          # -> figures/appendix/figA_nbse2_tunnelling (Elk maps of dft/nbse2_elk/)
inkscape scripts/paper/assets/fig1_pipeline.svg --export-type=pdf --export-filename=figures/paper/fig1_pipeline.pdf
```

Run the scripts from the repository root with `scripts/paper` and `src` importable
(`pip install -e .` covers `src`; the scripts find their neighbours themselves).
Fig. 1 is a drawing whose text needs the CMU Serif font. In `scripts/paper`,
`RUNS["nbse2"]` is the NbSe₂ run of the paper, `results/nbse2_tip`.

| In the paper | Source |
|---|---|
| Training datasets (App. A) | constants in `square_mirrored.py`, `nbse2/dataset.py` and `nbse2/tip.py`, `tase2/dataset.py`; `results/*/dataset/dataset.json` |
| Chiral TaSe₂ hoppings (App. A) | `dft/`, `src/fermidiffusion/tase2/data/chiral_tR_12x12.npy` |
| Fermi surface of NbSe₂ seen by the tip (Elk, App. A) | `dft/nbse2_tunnelling_fermi_surface/` (inputs, outputs, notebook, `fig_tunnelling_fs.py`) |
| Network and training (App. B) | `configs/dcond64.json`, `results/*/dcond64/training_history.json` |
| Benchmark, reference values, band position (App. C) | `results/paper/statistics.json` (square lattice, TaSe₂) and `results/nbse2_tip/paper_numbers.json` (NbSe₂, two maps per Fermi surface) |
| Guidance and shuffled QPI (App. C) | `results/paper/controls.json`, `controls_roundtrip_square_mirrored.json`, draws in `results/paper/controls/` |
| Deterministic baselines and the two valid answers (App. C) | `results/square_mirrored/dcond64/{baselines,degeneracy}/`, `analysis.json`, `paper_numbers.json` |
| Round trip and selected cut (Sec. IV, App. C) | `results/*/dcond64/roundtrip.json`, `results/*/dcond64/cut_energy.json`, `results/paper/cut_energy.json` (TaSe₂) |
| NbSe₂ retraining with two more maps per sample (App. C) | `results/nbse2_tip4/` (`dcond64/acceptance.json`, `paper_numbers.json`) |
| Experimental inference (Sec. V, App. D) | `results/{nbse2_tip,tase2_chiral}/experiment/inputs.npz`, `dcond64/roundtrip.json`, `dcond64/experiment/c6sym/`, `results/nbse2_tip/controls/chance_measured.json` |
| Direct comparison of the measured NbSe₂ maps with the reference band (App. D) | `nbse2_experiment` and `nbse2_contour_shift` in `results/paper/cut_energy.json` |
| Distance of the measured maps from the training set | `median_training_distance_percentile` in `results/{nbse2_tip,tase2_chiral}/dcond64/experiment/c6sym/summary.json` |
| Measured 1T-TaSe₂ (App. E) | `tase2_experiment` and `chance` in `results/paper/cut_energy.json` |
| Energy resolution of 1T-TaSe₂ (App. E) | `results/tase2_chiral/broadening/` (`broadening.json`, `oracle.npz`) |

The paper's figure files come from these outputs:

| Figure | File |
|---|---|
| Fig. 2 | `figures/paper/fig2_training.pdf` |
| Fig. 3 | `figures/paper/fig3_square_lattice.pdf` |
| Figs. 4 and 6 | `figures/nbse2_tip/paper/fig4_nbse2_tip.pdf`, `fig6_experiment_tip.pdf` |
| Fig. 5 | `figures/paper/fig5_tase2.pdf` |
| Model families, training, examples, controls, measured NbSe₂ | `figures/appendix/figA_models.pdf`, `figA_training.pdf`, `figA_examples.pdf`, `figA_controls.pdf`, `figA_experiment.pdf` (the last three also as `figures/nbse2_tip/paper/*_tip.pdf`) |
| Baselines and degeneracy | `figures/appendix/figA_baselines.pdf` |
| Fig. 7 (measured 1T-TaSe₂ and its energy resolution) | `figures/paper/fig7_tase2.pdf`, made from `figures/paper/figA_tase2_experiment.pdf` (a–d) and the energy-resolution test (e–i) |
| Energy resolution of 1T-TaSe₂, all panels | `figures/appendix/figA_tase2_broadening.pdf` (not in the paper) |
| Fermi surface of NbSe₂ seen by the tip | `figures/appendix/figA_nbse2_tunnelling.pdf` |

Some scripts of `scripts/nbse2_tip` and `scripts/mirrored` also compare the runs
with earlier versions of the square lattice and of NbSe₂ (without the tip),
which are not part of this repository. Those parts say so in their docstrings,
and their numbers are kept in the stored records.

The round-trip records are regenerated on a CPU (minutes to an hour with
several cores):

```bash
python scripts/pipeline.py --system square_mirrored --run-dir results/square_mirrored roundtrip
python -m fermidiffusion.nbse2.tip --run-dir results/nbse2_tip
python -m fermidiffusion.nbse2.tip --run-dir results/nbse2_tip --test-examples --examples
python -m fermidiffusion.tase2.roundtrip --run-dir results/tase2_chiral --model chiral --test-examples
python -m fermidiffusion.tase2.roundtrip --run-dir results/tase2_chiral --model chiral --examples
python -m fermidiffusion.tase2.broadening analyse --out-dir results/tase2_chiral/broadening   # files from Zenodo
```

and the datasets and the model inputs of the measured grids (the grids must be in
`data/`, see below):

```bash
python scripts/pipeline.py --system square_mirrored --run-dir DIR dataset
python scripts/pipeline.py --system nbse2_tip --run-dir DIR dataset
python scripts/pipeline.py --system tase2_chiral --run-dir DIR dataset
python scripts/pipeline.py --system nbse2_tip --run-dir DIR inputs
python scripts/pipeline.py --system tase2_chiral --run-dir DIR inputs --stride 5
python -m fermidiffusion.tase2.broadening inputs --out-dir DIR
```

### A whole run

`scripts/pipeline.py` runs one stage of a run, and writes a provenance record for
it. `scripts/submit_triton.py` chains all stages (dataset, training, benchmark
and, for the materials, the inference on the measured grid) as Slurm jobs, with
the settings of the published runs as defaults:

```bash
python scripts/submit_triton.py --dry-run run --system tase2_chiral --run-dir /path/to/runs/tase2_chiral
python scripts/mirrored/submit_mirrored.py --dry-run --run-dir /path/to/runs/square_mirrored
python scripts/nbse2_tip/submit_tip.py --dry-run --run-dir /path/to/runs/nbse2_tip
```

Their module, virtual-environment and partition defaults are those of the cluster
the runs were made on (Aalto's Triton) and can be changed on the command line.
On a V100, training took about 9 h for the square lattice (2400 training samples),
3.5 h for NbSe₂ and 2 h for TaSe₂.

## Weights and data

The trained checkpoints (1.5 GB each), the raw measured grids and the files above
GitHub's size limit are not in git. They are deposited on Zenodo:
[doi:10.5281/zenodo.24284695](https://doi.org/10.5281/zenodo.24284695).

| Zenodo file | Goes to |
|---|---|
| `Noise_model_square_mirrored_dcond64_best.pth`, `Encoder_square_mirrored_dcond64_best.pth` | checkpoints of `results/square_mirrored` |
| `Noise_model_nbse2_tip_dcond64_best.pth`, `Encoder_nbse2_tip_dcond64_best.pth` | checkpoints of `results/nbse2_tip` |
| `Noise_model_tase2_chiral_dcond64_best.pth`, `Encoder_tase2_chiral_dcond64_best.pth` | checkpoints of `results/tase2_chiral` |
| `square_mirrored_files_not_in_git.tar` | unpack in `results/square_mirrored/` (train split, baseline checkpoints, the two halves of the sigma = 0 draws) |
| `tase2_chiral_broadening_files_not_in_git.tar` | unpack in `results/tase2_chiral/broadening/` (broadened test maps and their draws) |
| `tase2_chiral_dcond64_c6sym_posterior.npz` | `results/tase2_chiral/dcond64/experiment/c6sym/posterior.npz` |
| `Grid Spectroscopy001.3ds` | `data/nbse2_experiment/` |
| `1T_TaSe2_monolayer.specgrid` | `data/1Ttase2_monolayer_experiment/` |

`results/*/weights.json`, the `ff_shared_only.json` files,
`results/tase2_chiral/posteriors.json` and `data/*/README.md` give the SHA256 of
every file. After downloading:

```bash
python scripts/link_weights.py results/square_mirrored --source /path/to/download --verify
```

links the checkpoints as `dcond64/weights/{noise_model,encoder}.pth`, where
`pipeline.py` and `tests/test_published_draws.py` look for them (likewise for
`results/nbse2_tip` and `results/tase2_chiral`). The checkpoints of the NbSe₂
retraining (`results/nbse2_tip4`) are not deposited, since that model is not
used in the paper; `weights.json` records their SHA256.

## Tests

`pytest tests` checks on a CPU (about two minutes):

- that the dataset generators reproduce stored samples from their seeds (TaSe₂
  bit for bit, the square lattice and NbSe₂ through the tip to FFT round-off),
- the T-matrix solvers against exact diagonalization, the chiral t(R) against
  the DFT band, and the symmetries of the chiral model,
- that every stored benchmark input and MaxMetric (for the square lattice also
  the MaxMetric against the mirror partner) follows from the test set, the seed
  and the stored predictions, and that the summaries match,
- with the measured grids in `data/`, that the stored model inputs follow from them.

With a GPU and the weights linked, `tests/test_published_draws.py` re-samples
the first draws of the NbSe₂ and TaSe₂ benchmarks, of the posteriors and of the
square-lattice controls and compares them with the stored ones. With pyqula installed (`.[verify]`),
`tests/test_pyqula.py` cross-checks the dispersions and the NbSe₂ CDW T-matrix.

## Reproducibility notes

- The published runs used PyTorch 2.10, Python 3.12 and diffusers 0.32.2 on
  V100 GPUs. `provenance/` records the host and package versions of every stage.
- Draws are seeded per sample, so re-sampling with the published weights gives
  the stored draws, bit for bit on the V100s of the published runs. Other GPUs
  may select different kernels; `tests/test_published_draws.py` allows
  differences below 1e-4 and requires the same MaxMetric. Retraining does not
  reproduce the weights, since GPU training is not deterministic.
- The networks see float32 images. The App. C statistics score against float64
  targets (`scripts/paper/common.py`).
- The clustering of the draws depends on the scikit-learn version through the
  sign convention of PCA (changed in scikit-learn 1.5).
- Fig. 2 embeds rasterized panels whose rendering depends slightly on the
  matplotlib and Inkscape versions. The data in it do not.

## Citation

If you use this code or its results, please cite the article (also in `CITATION.cff`):

```bibtex
@misc{Lupi2026,
  author        = {Lupi, Greta and Vesala, Kasper and Moustaj, Anouar and Wang, Ziying and Ganguli, Somesh C. and Fumega, Adolfo O. and Liljeroth, Peter and Lado, Jose L.},
  title         = {Learning {F}ermi surfaces from quasiparticle interference with conditional generative diffusion models},
  year          = {2026},
  eprint        = {2612.24484},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.str-el},
  url           = {https://arxiv.org/abs/2612.24484}
}
```

The trained models and the measured grids are cited through their Zenodo record,
[doi:10.5281/zenodo.24284695](https://doi.org/10.5281/zenodo.24284695).

## License

MIT, see `LICENSE`.
