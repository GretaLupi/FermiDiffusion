# FermiDiffusion

Code and results for *Learning Fermi surfaces from quasiparticle interference
with conditional diffusion models* by K. Vesala, G. Lupi, A. Moustaj, Z. Wang,
A. O. Fumega, P. Liljeroth and J. L. Lado.

A conditional denoising diffusion model is trained on simulated pairs of
quasiparticle-interference (QPI) maps and Fermi surfaces. For a given QPI map it
draws an ensemble of candidate Fermi surfaces. The repository covers three model
families (a single-band square lattice, monolayer 1H-NbSe₂ with its 3×3
charge-density wave, and monolayer 1T-TaSe₂ in the star-of-David phase with a
chiral band from DFT) and the application to measured QPI of 1H-NbSe₂ and
1T-TaSe₂.

Every number and figure of the paper can be recomputed on a CPU from the records
in this repository. Sampling or retraining the networks needs a GPU and the
trained weights ([Weights and data](#weights-and-data)).

## Installation

```bash
git clone https://github.com/GretaLupi/FermiDiffusion.git
cd FermiDiffusion
pip install -e ".[test]"            # add ",verify" for the optional pyqula cross-check
```

Python ≥ 3.10 and PyTorch ≥ 2.2. The package pins `diffusers==0.32.2`, since
the checkpoints are state dicts of that U-Net implementation.

## Layout

```
src/fermidiffusion/        the package
  model.py                 DDPM, QPI encoder, U-Net wrapper, sampler
  data.py, train.py        datasets, scaling and augmentation; training
  benchmark.py, metrics.py test-set sampling versus QPI noise; MaxMetric
  square_lattice.py        square-lattice model, exact T-matrix QPI, dataset
  square_roundtrip.py      round trip for the square lattice
  nbse2/                   1H-NbSe2: band and 3x3 CDW, T-matrix QPI, dataset, measured inputs, round trip
  tase2/                   1T-TaSe2: star-of-David lattice, chiral and 12-shell models, T-matrix QPI,
                           dataset, measured inputs, round trip; data/ holds the hoppings
  nanonis.py, createc.py   readers for the raw measured grids
  grids.py                 cleaning of the measured grids into QPI maps
  experiment.py            posterior sampling for measured inputs
  topology.py              clustering of the draws and distance of measured maps from the training set
configs/dcond64.json       network and training settings of the paper (dcond256.json: a wider variant)
scripts/pipeline.py        one stage of a run (dataset, train, benchmark, inputs, posterior, roundtrip, ...)
scripts/submit_triton.py   all stages of a run as a chain of Slurm jobs
scripts/link_weights.py    links the trained checkpoints into a run
scripts/paper/             statistics, controls and figures of the paper
results/square_lattice/    square-lattice run
results/nbse2/             1H-NbSe2 run, with the inference on the measured grid
results/tase2_chiral/      1T-TaSe2 run (chiral model), with the inference on the measured grid
results/paper/             statistics and controls of App. C
figures/paper/, figures/appendix/   the figures of the paper
data/                      descriptions of the measured grids (the raw files are not in git)
dft/                       DFT calculation behind the chiral TaSe2 model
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
dcond64/experiment/{raw,c6sym}/       NbSe2 and TaSe2: posterior draws for the measured inputs,
                                      their clustering and distance from the training set
experiment/                           NbSe2 and TaSe2: model inputs from the measured grid, VAE
weights.json                          file names, sizes and SHA256 of the trained checkpoints
provenance/                           one record per stage of the published run
```

## Reproducing the paper

From the stored records, on a CPU in a few minutes:

```bash
pytest tests                               # see Tests below
python scripts/paper/statistics.py         # -> results/paper/statistics.json
python scripts/paper/controls.py score     # -> results/paper/controls.json
python scripts/paper/controls.py roundtrip # -> results/paper/controls_roundtrip.json
python scripts/paper/paper_figures.py      # -> figures/paper/fig3_square_lattice, fig4_nbse2, fig5_tase2, fig6_experiment
python scripts/paper/fig2_training.py      # -> figures/paper/fig2_training (PDF and PNG need Inkscape)
python scripts/paper/figures.py            # -> figures/appendix/
inkscape scripts/paper/assets/fig1_pipeline.svg --export-type=pdf --export-filename=figures/paper/fig1_pipeline.pdf
```

Run the scripts from the repository root with `scripts/paper` and `src` importable
(`pip install -e .` covers `src`; the scripts find their neighbours themselves).
Fig. 1 is a drawing whose text needs the CMU Serif font.

| In the paper | Source |
|---|---|
| Training datasets (App. A) | constants in `square_lattice.py`, `nbse2/dataset.py`, `tase2/dataset.py`; `results/*/dataset/dataset.json` |
| Chiral TaSe₂ hoppings (App. A) | `dft/`, `src/fermidiffusion/tase2/data/chiral_tR_12x12.npy` |
| Network and training (App. B) | `configs/dcond64.json`, `results/*/dcond64/training_history.json` |
| Benchmark, reference values, band position (App. C) | `results/paper/statistics.json` (from `results/*/dcond64/benchmark/`) |
| Guidance and shuffled QPI (App. C) | `results/paper/controls.json`, `controls_roundtrip.json`, draws in `results/paper/controls/` |
| Round trip (Sec. IV, App. C) | `results/*/dcond64/roundtrip.json` |
| Experimental inference (Sec. V, App. D) | `results/{nbse2,tase2_chiral}/experiment/inputs.npz`, `dcond64/roundtrip.json`, `dcond64/experiment/c6sym/` |
| Distance of the measured maps from the training set | `median_training_distance_percentile` in `results/{nbse2,tase2_chiral}/dcond64/experiment/c6sym/summary.json` |
| Figures | `figures/paper/`, `figures/appendix/` |

The round-trip records are regenerated on a CPU (minutes to an hour with
several cores):

```bash
python scripts/pipeline.py --system square_lattice --run-dir results/square_lattice roundtrip
python -m fermidiffusion.square_roundtrip --run-dir results/square_lattice --test-examples
python -m fermidiffusion.nbse2.roundtrip --run-dir results/nbse2 --test-examples
python -m fermidiffusion.nbse2.roundtrip --run-dir results/nbse2 --examples 2 3 4 5 8
python -m fermidiffusion.tase2.roundtrip --run-dir results/tase2_chiral --model chiral --test-examples
python -m fermidiffusion.tase2.roundtrip --run-dir results/tase2_chiral --model chiral --examples
```

and the datasets and the model inputs of the measured grids (the grids must be in
`data/`, see below):

```bash
python scripts/pipeline.py --system square_lattice --run-dir DIR dataset
python scripts/pipeline.py --system nbse2 --run-dir DIR dataset
python scripts/pipeline.py --system tase2_chiral --run-dir DIR dataset
python scripts/pipeline.py --system nbse2 --run-dir DIR inputs
python scripts/pipeline.py --system tase2_chiral --run-dir DIR inputs --stride 5
```

### A whole run

`scripts/pipeline.py` runs one stage of a run, and writes a provenance record for
it. `scripts/submit_triton.py` chains all stages (dataset, training, benchmark
and, for the materials, the inference on the measured grid) as Slurm jobs, with
the settings of the published runs as defaults:

```bash
python scripts/submit_triton.py --dry-run run --system tase2_chiral --run-dir /path/to/runs/tase2_chiral
```

Its module, virtual-environment and partition defaults are those of the cluster
the runs were made on (Aalto's Triton) and can be changed on the command line.
Training takes about two hours per model on a V100.

## Weights and data

The trained checkpoints (1.5 GB each), the raw measured grids and the one
posterior file above GitHub's size limit are not in git. They are deposited on
Zenodo: [doi:10.5281/zenodo.24284695](https://doi.org/10.5281/zenodo.24284695).
`results/*/weights.json` and `results/tase2_chiral/posteriors.json` give their
file names and SHA256, and `data/*/README.md` those of the grids. After
downloading:

```bash
python scripts/link_weights.py results/square_lattice --source /path/to/download --verify
```

links the checkpoints as `dcond64/weights/{noise_model,encoder}.pth`, where
`pipeline.py` and `tests/test_published_draws.py` look for them (likewise for
`results/nbse2` and `results/tase2_chiral`). The grids go to
`data/nbse2_experiment/` and `data/1Ttase2_monolayer_experiment/`, and
`tase2_chiral_dcond64_c6sym_posterior.npz` goes to
`results/tase2_chiral/dcond64/experiment/c6sym/posterior.npz`.

## Tests

`pytest tests` checks on a CPU (about two minutes):

- that the dataset generators reproduce stored samples from their seeds (TaSe₂
  bit for bit, the square lattice and NbSe₂ to FFT round-off),
- the T-matrix solvers against exact diagonalization, the chiral t(R) against
  the DFT band, and the symmetries of the chiral model,
- that every stored benchmark input and MaxMetric follows from the test set,
  the seed and the stored predictions, and that the summaries match,
- with the measured grids in `data/`, that the stored model inputs follow from them.

With a GPU and the weights linked, `tests/test_published_draws.py` re-samples
the first draws of each benchmark, of the posteriors and of the controls and
compares them with the stored ones. With pyqula installed (`.[verify]`),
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

See `CITATION.cff`. The article reference will be added on publication.

## License

MIT, see `LICENSE`.
