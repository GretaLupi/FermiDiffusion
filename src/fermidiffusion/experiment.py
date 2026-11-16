"""Posterior samples for experimental QPI maps.

The model inputs (``inputs.npz``: ``bias_mV`` and one array of scaled 64 x 64 maps per
branch, ``raw`` and ``c6sym``) are made from the measured grids by
``tase2.grid_inputs`` and ``nbse2.experiment``. Each input gets DRAWS_PER_MAP draws
with fixed seeds; the shards of all inputs are merged into one posterior file.

    python -m fermidiffusion.experiment sample --config configs/dcond64.json --weights W \
        --inputs inputs.npz --branch c6sym --map 0 --output-dir shards/      # GPU, one map
    python -m fermidiffusion.experiment merge --inputs inputs.npz --branch c6sym \
        --shards shards/ --output posterior.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

BRANCHES = ("raw", "c6sym")
DRAWS_PER_MAP = 200
BATCH_SIZE = 10
SEED = 20260818


def scale_map(image: np.ndarray) -> np.ndarray:
    lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return -np.ones_like(image, dtype=np.float32)
    return (2.0 * (image - lo) / (hi - lo) - 1.0).astype(np.float32)


def c6_symmetrize(image: np.ndarray) -> np.ndarray:
    """Mean of the map and its rotations by 60, 120, ..., 300 degrees about the centre."""
    from scipy.ndimage import rotate

    rotated = [image] + [rotate(image, angle, reshape=False, order=3, mode="reflect")
                         for angle in (60, 120, 180, 240, 300)]
    return np.mean(np.stack(rotated), axis=0).astype(np.float32)


def shard_path(shard_dir, index: int) -> Path:
    return Path(shard_dir) / f"map_{index:02d}.npz"


def sample_map(config: dict, weights, inputs_path, branch: str, index: int, shard_dir) -> Path:
    """DRAWS_PER_MAP Fermi surfaces for one map. Draw j of map i uses the seed
    SEED + 1e6 i + j, so every draw is fixed independently of batching."""
    import torch

    from .model import SeededNoise, load_trained

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(inputs_path, allow_pickle=False) as data:
        qpi = torch.from_numpy(data[branch][index].astype(np.float32)).view(1, 1, 64, 64).to(device)
    ddpm, noise_model, encoder = load_trained(config, weights, device)
    seeds = SEED + index * 1_000_000 + np.arange(DRAWS_PER_MAP, dtype=np.int64)
    with torch.no_grad():
        context = encoder(qpi)
        chunks = []
        for start in range(0, DRAWS_PER_MAP, BATCH_SIZE):
            batch = seeds[start:start + BATCH_SIZE]
            out = ddpm.sample(noise_model, context.expand(len(batch), -1, -1, -1),
                              config["sampling"]["guidance_scale"],
                              SeededNoise(batch, ddpm.num_timesteps))
            chunks.append(out[:, 0].cpu().numpy().astype(np.float32))
            print(f"map {index}: {start + len(batch)}/{DRAWS_PER_MAP}", flush=True)
    path = shard_path(shard_dir, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, samples=np.concatenate(chunks), seed=seeds)
    return path


def merge(inputs_path, branch: str, shard_dir, output) -> None:
    """posterior.npz: samples (n_maps * DRAWS_PER_MAP, 64, 64) with map_index and seed
    per draw, and the conditioning map, bias and scan per map."""
    with np.load(inputs_path, allow_pickle=False) as data:
        qpi, bias, scan = data[branch], data["bias_mV"], data["scan"]
    samples, seeds = [], []
    for index in range(len(qpi)):
        with np.load(shard_path(shard_dir, index), allow_pickle=False) as shard:
            samples.append(shard["samples"])
            seeds.append(shard["seed"])
    np.savez_compressed(output, samples=np.concatenate(samples),
                        map_index=np.repeat(np.arange(len(qpi)), DRAWS_PER_MAP),
                        seed=np.concatenate(seeds), qpi=qpi, bias_mV=bias, scan=scan)


def main() -> None:
    from .model import load_config

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample")
    sample.add_argument("--config", type=Path, required=True)
    sample.add_argument("--weights", type=Path, required=True)
    sample.add_argument("--inputs", type=Path, required=True)
    sample.add_argument("--branch", choices=BRANCHES, required=True)
    sample.add_argument("--map", type=int, required=True)
    sample.add_argument("--output-dir", type=Path, required=True)
    combine = commands.add_parser("merge")
    combine.add_argument("--inputs", type=Path, required=True)
    combine.add_argument("--branch", choices=BRANCHES, required=True)
    combine.add_argument("--shards", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "sample":
        sample_map(load_config(args.config), args.weights, args.inputs, args.branch, args.map,
                   args.output_dir)
    else:
        merge(args.inputs, args.branch, args.shards, args.output)


if __name__ == "__main__":
    main()
