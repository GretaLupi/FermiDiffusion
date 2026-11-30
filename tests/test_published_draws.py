"""Re-sample the first batch of published draws from the published weights.

Needs a GPU and the checkpoints linked with scripts/link_weights.py. On the
V100s of the published runs the draws come out bit for bit; other GPUs may pick
different kernels. The test allows differences below 1e-4 and requires the
same MaxMetric.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fermidiffusion.benchmark import SEED as BENCHMARK_SEED
from fermidiffusion.data import load_split, perturb_qpi, to_unit_range
from fermidiffusion.experiment import SEED as POSTERIOR_SEED, scale_map
from fermidiffusion.metrics import maxmetric
from fermidiffusion.model import DDPM, GlobalNoise, SeededNoise, load_config, load_trained

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"square_mirrored": ROOT / "results" / "square_mirrored", "nbse2_tip": ROOT / "results" / "nbse2_tip",
        "tase2_chiral": ROOT / "results" / "tase2_chiral"}
BATCH = 10

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def models(run: str):
    weights = RUNS[run] / "dcond64" / "weights"
    if not (weights / "noise_model.pth").exists():
        pytest.skip("published weights not linked; see scripts/link_weights.py")
    return load_trained(load_config(ROOT / "configs" / "dcond64.json"), weights, torch.device("cuda"))


def compare(new: np.ndarray, published: np.ndarray, targets: np.ndarray | None = None) -> None:
    difference = float(np.max(np.abs(new - published)))
    print(f"max |new - published| = {difference:.3e}")
    assert difference < 1e-4
    if targets is not None:
        assert [maxmetric(a, t) for a, t in zip(new, targets)] == [maxmetric(b, t) for b, t in zip(published, targets)]


@pytest.mark.parametrize("run", ("nbse2_tip", "tase2_chiral"))
def test_benchmark(run):
    """sigma = 0: the first BATCH of the 300 draws. (The square-lattice benchmark was drawn in batches by
    square_mirrored.benchmark_job; its draws are checked through the controls below, which use per-sample seeds.)"""
    ddpm, noise_model, encoder = models(run)
    with np.load(RUNS[run] / "dcond64" / "benchmark" / "maxmetric_sigma_0.npz") as data:
        published, qpis, targets = data["predictions"][:BATCH], data["qpis"][:BATCH], data["targets"][:BATCH]
    test = load_split(RUNS[run] / "dataset" / "test.npz")
    generator = torch.Generator().manual_seed(BENCHMARK_SEED)
    rebuilt = np.stack([perturb_qpi(to_unit_range(torch.from_numpy(q.astype(np.float32))), 0.0, generator).numpy()
                        for q in test["qpi"][:BATCH]])
    assert np.array_equal(rebuilt, qpis)
    torch.manual_seed(BENCHMARK_SEED)
    torch.cuda.manual_seed_all(BENCHMARK_SEED)
    with torch.no_grad():
        qpi = torch.from_numpy(qpis[:, None]).cuda()
        new = ddpm.sample(noise_model, encoder(qpi), 3.0, GlobalNoise())[:, 0].cpu().numpy()
    compare(new, published, targets)


@pytest.mark.parametrize("run,branch", [("nbse2_tip", "c6sym"), ("tase2_chiral", "c6sym")])
def test_posterior(run, branch):
    """The first BATCH draws for experimental input 0."""
    path = RUNS[run] / "dcond64" / "experiment" / branch / "posterior.npz"
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is not in git (over 100 MB); see posteriors.json")
    ddpm, noise_model, encoder = models(run)
    with np.load(path) as data:
        published, qpi, seeds = data["samples"][:BATCH], data["qpi"][0], data["seed"][:BATCH]
    assert np.array_equal(seeds, POSTERIOR_SEED + np.arange(BATCH))
    with torch.no_grad():
        context = encoder(torch.from_numpy(qpi).view(1, 1, 64, 64).cuda())
        new = ddpm.sample(noise_model, context.expand(BATCH, -1, -1, -1), 3.0,
                          SeededNoise(seeds, ddpm.num_timesteps))[:, 0].cpu().numpy()
    compare(new, published)


@pytest.mark.parametrize("condition", ("w3", "shuffled_w3"))
def test_controls(condition):
    """Square lattice: the first BATCH test samples of one control condition."""
    run = "square_mirrored"
    ddpm, noise_model, encoder = models(run)
    with np.load(ROOT / "results" / "paper" / "controls" / f"{run}_{condition}.npz") as data:
        published, order, seeds = data["predictions"][:BATCH], data["qpi_indices"][:BATCH], data["seeds"][:BATCH]
        items, w = data["dataset_indices"][:BATCH], float(data["guidance_scale"])
    test = load_split(RUNS[run] / "dataset" / "test.npz")
    qpis = np.stack([scale_map(q.astype(np.float32)) for q in test["qpi"]])
    with torch.no_grad():
        context = encoder(torch.from_numpy(qpis[order]).unsqueeze(1).cuda())
        new = ddpm.sample(noise_model, context, w, SeededNoise(seeds, ddpm.num_timesteps))[:, 0].cpu().numpy()
    compare(new, published, np.log(test["fermi"][items].astype(np.float64)))


def test_schedule_matches_published():
    """The DDPM buffers computed from the config equal the ones saved at training time."""
    for run in RUNS:
        record = json.loads((RUNS[run] / "weights.json").read_text())
        path = Path(record["dcond64"]["noise_model"]["path"].replace("Noise_model_", "Diffusion_"))
        if not path.exists():
            pytest.skip("published checkpoints not reachable")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        ddpm = DDPM(**load_config(ROOT / "configs" / "dcond64.json")["ddpm"])
        for key in ("betas", "alphas", "alphabars"):
            assert torch.equal(saved[key], getattr(ddpm, key))
