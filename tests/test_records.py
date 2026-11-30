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
RUNS = {"square_mirrored": ROOT / "results" / "square_mirrored", "nbse2_tip": ROOT / "results" / "nbse2_tip",
        "tase2_chiral": ROOT / "results" / "tase2_chiral"}
# Experimental inputs of the published runs: measured grid and how the inputs were made from it
EXPERIMENTS = {"nbse2_tip": "nbse2", "tase2_chiral": "1ttase2_monolayer"}


# Runs drawn with fermidiffusion.benchmark; square_mirrored has its own benchmark layout (square_mirrored.benchmark_job)
STANDARD = ("nbse2_tip", "tase2_chiral")


@pytest.mark.parametrize("run", STANDARD)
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


def test_square_mirrored_benchmark_inputs_and_scores():
    """As above for the mirrored square lattice: every sigma of square_mirrored.SIGMAS, sigma = 0 on the whole
    test set from its two jobs, and MaxMetric against both valid Fermi surfaces (the target and the target
    rolled by (pi, pi))."""
    from fermidiffusion import square_mirrored as sm

    run = RUNS["square_mirrored"]
    test = load_split(run / "dataset" / "test.npz")
    folder = run / "dcond64" / "benchmark"
    n_test = len(test["qpi"])
    for sigma_index, sigma in enumerate(sm.SIGMAS):
        with np.load(sm.draw_file(folder, sigma_index)) as data:
            draws = {key: data[key] for key in data.files}
        jobs = [0, sm.N_BENCH_JOBS - 1] if sigma_index == 0 else [sigma_index]
        ids, qpis = [], []
        for job in jobs:
            index, items, _ = sm.benchmark_job(job, n_test)
            assert index == sigma_index
            generator = torch.Generator().manual_seed(sm.BENCH_SEED + 100000 * job)
            qpis += [perturb_qpi(to_unit_range(torch.from_numpy(test["qpi"][i].astype(np.float32))), sigma,
                                 generator).numpy() for i in items]
            ids += list(items)
        assert np.array_equal(draws["dataset_indices"], ids)
        assert np.array_equal(np.stack(qpis).astype(np.float32), draws["qpis"])
        targets = np.stack([prepare_target(torch.from_numpy(test["fermi"][i].astype(np.float32))).numpy()
                            for i in ids])
        np.testing.assert_allclose(targets, draws["targets"], rtol=0, atol=1e-6)
        assert np.array_equal([maxmetric(p, t) for p, t in zip(draws["predictions"], draws["targets"])],
                              draws["maxmetric"])
        assert np.array_equal([maxmetric(p, sm.roll(t)) for p, t in zip(draws["predictions"], draws["targets"])],
                              draws["partner_maxmetric"])


@pytest.mark.parametrize("run", STANDARD)
def test_benchmark_summary(run):
    folder = RUNS[run] / "dcond64" / "benchmark"
    assert benchmark.summary(folder, run) == json.loads((folder / "summary.json").read_text())


@pytest.mark.parametrize("run", sorted(RUNS))
def test_dataset_files_match_their_record(run):
    """Every split matches the SHA256 of the dataset record. A split over GitHub's 100 MB limit (the square-lattice
    train split) is left out of git, recorded in ff_shared_only.json and archived on Zenodo; it is checked when
    it has been copied in."""
    record = json.loads((RUNS[run] / "dataset" / "dataset.json").read_text())
    outside = RUNS[run] / "ff_shared_only.json"
    outside = json.loads(outside.read_text())["files"] if outside.exists() else {}
    for split, entry in record["files"].items():
        path = RUNS[run] / "dataset" / f"{split}.npz"
        if not path.exists():
            assert outside[f"dataset/{split}.npz"]["sha256"] == entry["sha256"], split
            continue
        assert sha256(path) == entry["sha256"]


@pytest.mark.parametrize("run", sorted(EXPERIMENTS))
def test_experiment_inputs(run, tmp_path):
    """The stored model inputs follow from the measured grid (not in git; see data/*/README.md)."""
    grid = EXPERIMENTS[run]
    if not GRIDS[grid]["path"].exists():
        pytest.skip(f"measured grid {GRIDS[grid]['path'].name} not in data/")
    if run == "nbse2_tip":
        from fermidiffusion.nbse2.experiment import prepare_inputs
        prepare_inputs(tmp_path / "inputs.npz")
    else:
        from fermidiffusion.tase2.grid_inputs import prepare_inputs
        prepare_inputs(grid, tmp_path / "inputs.npz", stride=5)
    with np.load(tmp_path / "inputs.npz") as new, np.load(RUNS[run] / "experiment" / "inputs.npz") as stored:
        assert sorted(new.files) == sorted(stored.files)
        for key in stored.files:
            assert np.array_equal(new[key], stored[key]), key


@pytest.mark.parametrize("run,branch", [("nbse2_tip", "c6sym"), ("tase2_chiral", "c6sym")])
def test_posteriors_are_conditioned_on_the_stored_inputs(run, branch):
    path = RUNS[run] / "dcond64" / "experiment" / branch / "posterior.npz"
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is not in git (over 100 MB); see posteriors.json")
    with np.load(RUNS[run] / "experiment" / "inputs.npz") as inputs, np.load(path) as posterior:
        assert np.array_equal(posterior["qpi"], inputs[branch])
        assert np.array_equal(posterior["bias_mV"], inputs["bias_mV"])
        assert posterior["samples"].shape == (len(inputs["bias_mV"]) * 200, 64, 64)
