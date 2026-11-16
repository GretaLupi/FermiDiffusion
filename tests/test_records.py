"""The stored results are consistent with the code that reads and summarizes them."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fermidiffusion import benchmark
from fermidiffusion.data import load_split, perturb_qpi, prepare_target, to_unit_range
from fermidiffusion.grids import GRIDS
from fermidiffusion.metrics import maxmetric
from fermidiffusion.utils import sha256

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"square_lattice": ROOT / "results" / "square_lattice", "nbse2": ROOT / "results" / "nbse2",
        "tase2_chiral": ROOT / "results" / "tase2_chiral"}
# Experimental inputs of the published runs: measured grid and how the inputs were made from it
EXPERIMENTS = {"nbse2": "nbse2", "tase2_chiral": "1ttase2_monolayer"}


@pytest.mark.parametrize("run", sorted(RUNS))
def test_benchmark_inputs_and_scores(run):
    """The stored QPIs follow from the test set and the seed; every MaxMetric
    follows from the stored prediction and target. The targets were scaled with
    a different operation order, which moves a few pixels by a few float32 ulps
    and changes none of the scores."""
    test = load_split(RUNS[run] / "dataset" / "test.npz")
    for index, sigma in enumerate(benchmark.SIGMAS):
        with np.load(benchmark.draw_file(RUNS[run] / "dcond64" / "benchmark", index)) as data:
            draws = {key: data[key] for key in data.files}
        ids = draws["dataset_indices"]
        assert np.array_equal(ids, np.arange(benchmark.N_DRAWS) % len(test["qpi"]))
        generator = torch.Generator().manual_seed(benchmark.SEED + 100000 * index)
        qpis = np.stack([perturb_qpi(to_unit_range(torch.from_numpy(test["qpi"][i].astype(np.float32))), sigma,
                                     generator).numpy() for i in ids])
        assert np.array_equal(qpis, draws["qpis"])
        targets = np.stack([prepare_target(torch.from_numpy(test["fermi"][i].astype(np.float32))).numpy()
                            for i in ids])
        np.testing.assert_allclose(targets, draws["targets"], rtol=0, atol=1e-6)
        assert np.array_equal([maxmetric(p, t) for p, t in zip(draws["predictions"], draws["targets"])],
                              draws["maxmetric"])


@pytest.mark.parametrize("run", sorted(RUNS))
def test_benchmark_summary(run):
    folder = RUNS[run] / "dcond64" / "benchmark"
    assert benchmark.summary(folder, run) == json.loads((folder / "summary.json").read_text())


@pytest.mark.parametrize("run", sorted(RUNS))
def test_dataset_files_match_their_record(run):
    record = json.loads((RUNS[run] / "dataset" / "dataset.json").read_text())
    for split, entry in record["files"].items():
        assert sha256(RUNS[run] / "dataset" / f"{split}.npz") == entry["sha256"]


@pytest.mark.parametrize("run", sorted(EXPERIMENTS))
def test_experiment_inputs(run, tmp_path):
    """The stored model inputs follow from the measured grid (not in git; see data/*/README.md)."""
    grid = EXPERIMENTS[run]
    if not GRIDS[grid]["path"].exists():
        pytest.skip(f"measured grid {GRIDS[grid]['path'].name} not in data/")
    if run == "nbse2":
        from fermidiffusion.nbse2.experiment import prepare_inputs
        prepare_inputs(tmp_path / "inputs.npz")
    else:
        from fermidiffusion.tase2.grid_inputs import prepare_inputs
        prepare_inputs(grid, tmp_path / "inputs.npz", stride=5)
    with np.load(tmp_path / "inputs.npz") as new, np.load(RUNS[run] / "experiment" / "inputs.npz") as stored:
        assert sorted(new.files) == sorted(stored.files)
        for key in stored.files:
            assert np.array_equal(new[key], stored[key]), key


@pytest.mark.parametrize("run,branch", [("nbse2", "raw"), ("nbse2", "c6sym"), ("tase2_chiral", "c6sym")])
def test_posteriors_are_conditioned_on_the_stored_inputs(run, branch):
    path = RUNS[run] / "dcond64" / "experiment" / branch / "posterior.npz"
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is not in git (over 100 MB); see posteriors.json")
    with np.load(RUNS[run] / "experiment" / "inputs.npz") as inputs, np.load(path) as posterior:
        assert np.array_equal(posterior["qpi"], inputs[branch])
        assert np.array_equal(posterior["bias_mV"], inputs["bias_mV"])
        assert posterior["samples"].shape == (len(inputs["bias_mV"]) * 200, 64, 64)
