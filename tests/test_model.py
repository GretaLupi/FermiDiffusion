"""Network and sampler: checkpoint compatibility and basic properties (CPU)."""

from pathlib import Path

import numpy as np
import torch

from fermidiffusion.data import Augment, to_unit_range
from fermidiffusion.model import DDPM, NoiseModel, QPIEncoder, SeededNoise, load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "dcond64.json")


def test_encoder_matches_checkpoint_layout():
    """Parameter names and shapes of the trained d_cond = 64 encoder."""
    shapes = {key: tuple(value.shape) for key, value in QPIEncoder(CONFIG["encoder"]).state_dict().items()}
    assert shapes["net.0.block.conv.weight"] == (16, 1, 3, 3)
    assert shapes["net.2.block.conv.weight"] == (32, 32, 4, 4)
    assert shapes["net.6.block.norm.weight"] == (64,)
    assert len(shapes) == 7 * 4


def test_encoder_gives_16x16_tokens():
    for name in ("dcond64", "dcond256"):
        config = load_config(ROOT / "configs" / f"{name}.json")
        out = QPIEncoder(config["encoder"])(torch.zeros(2, 1, 64, 64))
        assert out.shape == (2, config["unet"]["cross_attention_dim"], 16, 16)


def test_seeded_noise_depends_only_on_the_seed():
    a = SeededNoise([5, 6, 7], 20).bank
    b = SeededNoise([7], 20).bank
    assert torch.equal(a[:, 2], b[:, 0])


def test_sampler_runs_and_null_guidance_ignores_the_context():
    torch.manual_seed(0)
    unet = dict(CONFIG["unet"], block_out_channels=[32, 64], layers_per_block=1,
                down_block_types=["DownBlock2D", "CrossAttnDownBlock2D"],
                up_block_types=["CrossAttnUpBlock2D", "UpBlock2D"])
    noise_model, ddpm = NoiseModel(unet).eval(), DDPM(10, 1e-3, 5e-2)
    context = torch.randn(2, 64, 16, 16)
    first = ddpm.sample(noise_model, context, 0.0, SeededNoise([1, 2], 10))
    second = ddpm.sample(noise_model, context * 3, 0.0, SeededNoise([1, 2], 10))
    assert first.shape == (2, 1, 64, 64) and torch.equal(first, second)


def test_scaling_and_augmentation():
    grid = torch.linspace(-1, 1, 64)
    image = 2 + 5 * torch.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / 0.2)
    scaled = to_unit_range(image)
    assert scaled.min() == -1 and scaled.max() == 1
    torch.manual_seed(0)
    augmented = Augment(**CONFIG["training"]["augmentation"])(scaled)
    assert augmented.min() == -1 and augmented.max() == 1
    assert not torch.equal(augmented, scaled)
    assert np.isclose(np.corrcoef(augmented.ravel(), scaled.ravel())[0, 1], 1, atol=0.05)
