"""Paired QPI / Fermi-surface datasets and their preprocessing.

Both images are min-max scaled to [-1, 1] per image; the Fermi surface is
log-scaled first. During training the QPI is also blurred and perturbed with
multiplicative and additive Gaussian noise, then scaled to [-1, 1] again.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


def to_unit_range(x: torch.Tensor) -> torch.Tensor:
    """Min-max scale to [-1, 1]; a constant image maps to -1."""
    lo, hi = x.min(), x.max()
    if hi > lo:
        return 2 * ((x - lo) / (hi - lo)) - 1
    return torch.full_like(x, -1.0)


def prepare_target(fermi: torch.Tensor) -> torch.Tensor:
    return to_unit_range(torch.log(fermi))


def perturb_qpi(qpi: torch.Tensor, sigma: float, generator: torch.Generator | None = None):
    """``c -> c (1 + sigma m) + sigma a`` with standard-normal m, a per pixel,
    applied to a scaled map and followed by rescaling."""
    if sigma > 0:
        multiplicative = torch.randn(qpi.shape, generator=generator, dtype=qpi.dtype)
        additive = torch.randn(qpi.shape, generator=generator, dtype=qpi.dtype)
        qpi = qpi * (1.0 + sigma * multiplicative) + sigma * additive
    return to_unit_range(qpi)


class Augment:
    """Training-time QPI augmentation: a Gaussian blur with probability
    ``blur_probability`` (width drawn uniformly from ``blur_sigma``), then
    multiplicative and additive Gaussian noise of scale ``noise_scale``."""

    def __init__(self, blur_probability: float, blur_sigma: tuple[float, float],
                 blur_kernel_size: int, noise_scale: float):
        self.blur_probability = blur_probability
        self.blur_sigma = blur_sigma
        self.blur_kernel_size = blur_kernel_size
        self.noise_scale = noise_scale

    def __call__(self, qpi: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) < self.blur_probability:
            width = float(torch.empty(()).uniform_(*self.blur_sigma))
            qpi = TF.gaussian_blur(qpi.unsqueeze(0), self.blur_kernel_size, [width, width]).squeeze(0)
        qpi = qpi * (torch.randn_like(qpi) * self.noise_scale + 1)
        qpi = qpi + torch.randn_like(qpi) * self.noise_scale
        return to_unit_range(qpi)


def load_split(path) -> dict[str, np.ndarray]:
    """All arrays of a dataset NPZ (``qpi`` and ``fermi`` are (N, 64, 64))."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


class PairDataset(Dataset):
    """(target, QPI) pairs, each of shape (1, 64, 64) and scaled to [-1, 1]."""

    def __init__(self, path, augment: Augment | None = None):
        with np.load(path, allow_pickle=False) as data:
            self.qpi = data["qpi"].astype(np.float32)
            self.fermi = data["fermi"].astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.qpi)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        target = prepare_target(torch.from_numpy(self.fermi[index]))
        qpi = to_unit_range(torch.from_numpy(self.qpi[index]))
        if self.augment is not None:
            qpi = self.augment(qpi)
        return target.unsqueeze(0), qpi.unsqueeze(0)
