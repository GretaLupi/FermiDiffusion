"""Conditional DDPM that samples Fermi surfaces given a QPI map.

A small convolutional encoder turns the 64x64 QPI map into a 16x16 grid of
context tokens. The noise model is the diffusers ``UNet2DConditionModel``,
which attends to those tokens at every resolution level. Classifier-free
guidance uses an all-zero context as the null condition.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel
from torch import nn

IMAGE_SIZE = 64


def load_config(path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def _num_groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Convolution, group normalization, ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=1)
        self.norm = nn.GroupNorm(_num_groups(out_channels), out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.norm(self.conv(x)))


class EncoderLayer(nn.Module):
    """``Conv`` keeps the resolution (3x3); ``Down`` halves it (4x4, stride 2)."""

    SHAPES = {"Conv": (3, 1), "Down": (4, 2)}

    def __init__(self, kind: str, in_channels: int, out_channels: int):
        super().__init__()
        kernel_size, stride = self.SHAPES[kind]
        # The extra `block` level matches the parameter names of the trained checkpoints.
        self.block = ConvBlock(in_channels, out_channels, kernel_size, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class QPIEncoder(nn.Module):
    """Maps a (B, 1, 64, 64) QPI map to (B, d_cond, 16, 16) context features."""

    def __init__(self, layers: list[list]):
        super().__init__()
        self.net = nn.Sequential(*(EncoderLayer(*layer) for layer in layers))

    def forward(self, qpi: torch.Tensor) -> torch.Tensor:
        return self.net(qpi)


class NoiseModel(nn.Module):
    """Predicts the noise in x_t, attending to the encoded QPI as a token sequence."""

    def __init__(self, unet_config: dict):
        super().__init__()
        self.unet = UNet2DConditionModel(**unet_config)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        tokens = context.flatten(2).permute(0, 2, 1)
        return self.unet(x, t, tokens).sample


class GlobalNoise:
    """Noise from torch's global generators: x_T from the CPU generator, the
    per-step noise from the generator of the device. The sealed-test benchmark
    sampled this way, so reruns must seed the global generators."""

    def initial(self, shape, device) -> torch.Tensor:
        return torch.randn(shape).to(device)

    def step(self, step: int, x: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(x)


class SeededNoise:
    """One CPU generator per draw, so each draw is fixed by its seed alone and
    does not depend on batching. Used for the experimental posteriors and the
    guidance and shuffled-QPI controls."""

    def __init__(self, seeds, num_timesteps: int):
        streams = []
        for seed in seeds:
            generator = torch.Generator().manual_seed(int(seed))
            streams.append(torch.randn((num_timesteps + 1, 1, IMAGE_SIZE, IMAGE_SIZE),
                                       generator=generator))
        self.bank = torch.stack(streams, dim=1)

    def initial(self, shape, device) -> torch.Tensor:
        self.bank = self.bank.to(device)
        if self.bank[0].shape != torch.Size(shape):
            raise ValueError(f"{self.bank.shape[1]} seeds for a batch of {shape[0]}")
        return self.bank[0]

    def step(self, step: int, x: torch.Tensor) -> torch.Tensor:
        return self.bank[step + 1]


class DDPM(nn.Module):
    """DDPM with a linear beta schedule and the noise-prediction loss."""

    def __init__(self, num_timesteps: int, beta_min: float, beta_max: float):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.register_buffer("betas", torch.linspace(beta_min, beta_max, num_timesteps))
        self.register_buffer("alphas", 1 - self.betas)
        self.register_buffer("alphabars", torch.cumprod(self.alphas, dim=0))

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        shape = (-1,) + (1,) * (x0.ndim - 1)
        return (torch.sqrt(self.alphabars)[t].view(shape) * x0
                + torch.sqrt(1 - self.alphabars)[t].view(shape) * noise)

    def loss(self, noise_model: NoiseModel, x0: torch.Tensor, t: torch.Tensor,
             context: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(x0)
        return F.mse_loss(noise_model(self.add_noise(x0, t, noise), t, context), noise)

    @torch.no_grad()
    def sample(self, noise_model: NoiseModel, context: torch.Tensor, guidance_scale: float,
               noise: GlobalNoise | SeededNoise) -> torch.Tensor:
        """Draw one Fermi surface per row of ``context`` (the encoded QPI)."""
        batch, device = context.shape[0], context.device
        x = noise.initial((batch, 1, IMAGE_SIZE, IMAGE_SIZE), device)
        null = torch.zeros_like(context)
        for step, t in enumerate(range(self.num_timesteps - 1, -1, -1)):
            timesteps = torch.full((batch,), t, dtype=torch.long, device=device)
            if guidance_scale == 0:
                eps = noise_model(x, timesteps, null)
            elif guidance_scale == 1:
                eps = noise_model(x, timesteps, context)
            else:
                conditional = noise_model(x, timesteps, context)
                unconditional = noise_model(x, timesteps, null)
                eps = unconditional + guidance_scale * (conditional - unconditional)
            alpha, beta, alphabar = self.alphas[t], self.betas[t], self.alphabars[t]
            mean = torch.sqrt(1.0 / alpha) * x - (beta / torch.sqrt(alpha * (1.0 - alphabar))) * eps
            z = noise.step(step, x)
            x = mean if t == 0 else mean + torch.sqrt(beta) * z
        return x


def build(config: dict) -> tuple[DDPM, NoiseModel, QPIEncoder]:
    return DDPM(**config["ddpm"]), NoiseModel(config["unet"]), QPIEncoder(config["encoder"])


def load_trained(config: dict, weights_dir, device) -> tuple[DDPM, NoiseModel, QPIEncoder]:
    """The schedule and the trained networks, in eval mode on ``device``.

    ``weights_dir`` holds ``noise_model.pth`` and ``encoder.pth``, the
    checkpoint with the lowest validation loss.
    """
    ddpm, noise_model, encoder = build(config)
    for module, name in ((noise_model, "noise_model.pth"), (encoder, "encoder.pth")):
        state = torch.load(Path(weights_dir) / name, map_location="cpu", weights_only=True)
        module.load_state_dict(state)
    for module in (ddpm, noise_model, encoder):
        module.to(device).eval().requires_grad_(False)
    return ddpm, noise_model, encoder
