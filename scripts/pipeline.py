#!/usr/bin/env python3
"""One stage of a run: dataset -> training -> benchmark (-> experimental inference).

    python scripts/pipeline.py --system tase2_chiral --run-dir results/tase2_chiral STAGE [options]

Stages (GPU stages need a CUDA device; scripts/submit_triton.py chains them on Triton):

    dataset                                    simulate, split and check the dataset (CPU; tase2_chiral: the chiral
                                               model of the paper, tase2: the achiral 12-shell model)
    train      --dim D                         train the d_cond = D model (GPU, ~2 h)
    benchmark  --dim D --index S               sample sigma number S of 0..3 (GPU)
    summarize  --dim D                         benchmark summary (CPU)
    inputs     [--grid G] [--stride k]         experimental model inputs from a measured grid G of grids.GRIDS
                                               (CPU; every k-th bias window; default 1ttase2_monolayer or nbse2)
    vae                                        Fermi-surface VAE for clustering (TaSe2, NbSe2)
    posterior  --dim D --branch B --index M    draws for experimental input M (GPU)
    cluster    --dim D --branch B              merge the draws and cluster them (TaSe2, NbSe2; CPU)
    roundtrip  --dim D                         round-trip QPI correlation, test set and experiment (CPU)
    degeneracy --dim D --index K               square_mirrored: shard K of the degeneracy draws (GPU)
    baselines  --dim D                         square_mirrored: lookup and deterministic baselines (GPU)
    analysis   --dim D                         square_mirrored: every metric of the comparison (CPU)
    zbenchmark --dim D --index K               nbse2_tip: one draw per test sample at tip height K of
                                               nbse2.tip.FIXED_HEIGHTS, sigma = 0 (GPU)

square_mirrored (fermidiffusion.square_mirrored) is the square lattice with t' and t'' of both signs:
benchmark --index runs 0..8 (eight sigmas, sigma = 0 in two halves). nbse2_tip (fermidiffusion.nbse2.tip) is
NbSe2 with the QPI seen through a tip at a random height; its experimental inputs come from the measured grid, as for nbse2.
nbse2_tip4 is nbse2_tip with two more training maps per sample (nbse2.tip.EXTRA_COPIES), same test sets.

Every stage writes provenance/<stage>.json (status, Slurm job, host, package
versions, timing) in the run directory, and is skipped if already completed.
Model weights go to <run>/dcond<D>/weights/, which git ignores.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
TASE2_MODELS = {"tase2": "12shell", "tase2_chiral": "chiral"}     # system -> tase2.model.MODELS key
PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "torchvision", "diffusers", "fermidiffusion")


class Run:
    def __init__(self, system: str, root: Path):
        self.system, self.root = system, root

    def dataset(self, split: str) -> Path:
        return self.root / "dataset" / f"{split}.npz"

    def config(self, dim: int) -> Path:
        return CONFIGS / f"dcond{dim}.json"

    def model(self, dim: int) -> Path:
        return self.root / f"dcond{dim}"

    def weights(self, dim: int) -> Path:
        return self.model(dim) / "weights"

    def experiment(self, dim: int, branch: str) -> Path:
        return self.model(dim) / "experiment" / branch

    @property
    def inputs(self) -> Path:
        return self.root / "experiment" / "inputs.npz"

    @property
    def vae(self) -> Path:
        return self.root / "experiment" / "vae.pt"


def build_dataset(run: Run, args) -> None:
    if run.system == "square_lattice":
        from fermidiffusion.square_lattice import build_dataset as build
    elif run.system == "square_mirrored":
        from fermidiffusion.square_mirrored import build_dataset as build
    elif run.system == "nbse2":
        from fermidiffusion.nbse2.dataset import build_dataset as build
    elif run.system in ("nbse2_tip", "nbse2_tip4"):
        from functools import partial

        from fermidiffusion.nbse2.tip import build_dataset
        build = partial(build_dataset, extra=run.system == "nbse2_tip4")
    else:
        from fermidiffusion.tase2.dataset import build_dataset

        def build(output):
            build_dataset(output, TASE2_MODELS[run.system])
    build(run.root / "dataset")


def train(run: Run, args) -> None:
    """Training runs in a subprocess and is judged by what it wrote: the 2026.1
    PyTorch module on Triton can crash on exit after training has finished."""
    from fermidiffusion.model import load_config

    weights = run.weights(args.dim)
    if (weights / "noise_model.pth").exists():
        raise RuntimeError(f"{weights} already holds a model; refusing to overwrite it")
    completed = subprocess.run([sys.executable, "-m", "fermidiffusion.train", "--config", run.config(args.dim),
                                "--train", run.dataset("train"), "--validation", run.dataset("validation"),
                                "--output-dir", weights], check=False)
    history = json.loads((weights / "training_history.json").read_text())
    epochs = load_config(run.config(args.dim))["training"]["epochs"]
    if len(history["validation_loss"]) != epochs or not (weights / "encoder.pth").exists():
        raise RuntimeError(f"training incomplete (exit code {completed.returncode})")
    (run.model(args.dim) / "training_history.json").write_text((weights / "training_history.json").read_text())


def benchmark(run: Run, args) -> None:
    from fermidiffusion.benchmark import sample
    from fermidiffusion.model import load_config

    if run.system == "square_mirrored":
        from fermidiffusion.square_mirrored import sample_benchmark as sample
    sample(load_config(run.config(args.dim)), run.weights(args.dim), run.dataset("test"), args.index,
           run.model(args.dim) / "benchmark")


def zbenchmark(run: Run, args) -> None:
    from fermidiffusion.model import load_config
    from fermidiffusion.nbse2.tip import FIXED_FILE, sample_fixed_height

    weights, folder = run.weights(args.dim), run.model(args.dim) / "benchmark_z"
    if args.weights:     # another run's model on the same inputs
        weights, folder = args.weights, run.model(args.dim) / f"benchmark_z_{args.weights_name}"
    sample_fixed_height(load_config(run.config(args.dim)), weights, run.root / "dataset" / FIXED_FILE, args.index,
                        folder)


def degeneracy(run: Run, args) -> None:
    from fermidiffusion.model import load_config
    from fermidiffusion.square_mirrored import sample_degeneracy

    sample_degeneracy(load_config(run.config(args.dim)), run.weights(args.dim), run.dataset("test"), args.index,
                      run.model(args.dim) / "degeneracy")


def baselines(run: Run, args) -> None:
    from fermidiffusion.square_mirrored import baselines as run_baselines

    run_baselines(run.root, args.dim)


def analysis(run: Run, args) -> None:
    from fermidiffusion.square_mirrored import analysis as run_analysis

    run_analysis(run.root, args.dim)


def summarize(run: Run, args) -> None:
    from fermidiffusion.benchmark import summarize as write_summary

    write_summary(run.model(args.dim) / "benchmark", run.system)


def inputs(run: Run, args) -> None:
    run.inputs.parent.mkdir(parents=True, exist_ok=True)
    if run.system in ("nbse2", "nbse2_tip", "nbse2_tip4"):   # the measured inputs do not depend on the training set
        from fermidiffusion.grids import Grid
        from fermidiffusion.nbse2.experiment import prepare_inputs
        prepare_inputs(run.inputs, Grid.load(args.grid or "nbse2"))
    else:
        from fermidiffusion.tase2.grid_inputs import prepare_inputs
        prepare_inputs(args.grid or "1ttase2_monolayer", run.inputs, stride=args.stride)


def vae(run: Run, args) -> None:
    from fermidiffusion.topology import train_vae

    run.vae.parent.mkdir(parents=True, exist_ok=True)
    record = train_vae(run.dataset("train"), run.dataset("validation"), run.vae)
    (run.vae.parent / "vae_history.json").write_text(json.dumps(record, indent=2) + "\n")


def posterior(run: Run, args) -> None:
    from fermidiffusion.experiment import sample_map
    from fermidiffusion.model import load_config

    sample_map(load_config(run.config(args.dim)), run.weights(args.dim), run.inputs, args.branch, args.index,
               run.experiment(args.dim, args.branch) / "shards")


def cluster(run: Run, args) -> None:
    from fermidiffusion.experiment import merge
    from fermidiffusion.topology import cluster as fit_clusters

    output = run.experiment(args.dim, args.branch)
    merge(run.inputs, args.branch, output / "shards", output / "posterior.npz")
    fit_clusters(output / "posterior.npz", run.vae, run.dataset("train"), run.dataset("validation"), output)


def roundtrip(run: Run, args) -> None:
    if run.system == "square_lattice":
        from fermidiffusion.square_roundtrip import run as run_roundtrip
        run_roundtrip(run.root, args.dim)
    elif run.system == "square_mirrored":
        from fermidiffusion.square_mirrored import roundtrip as run_roundtrip
        run_roundtrip(run.root, args.dim)
    elif run.system == "nbse2":
        from fermidiffusion.nbse2.roundtrip import run as run_roundtrip
        run_roundtrip(run.root, args.dim)
    elif run.system in ("nbse2_tip", "nbse2_tip4"):
        from fermidiffusion.nbse2.tip import roundtrip as run_roundtrip
        run_roundtrip(run.root, args.dim)
    elif run.system in TASE2_MODELS:
        from fermidiffusion.tase2.roundtrip import run as run_roundtrip
        run_roundtrip(run.root, args.dim, TASE2_MODELS[run.system])
    else:
        raise ValueError(f"no roundtrip stage for {run.system}")


STAGES = {"dataset": build_dataset, "train": train, "benchmark": benchmark, "summarize": summarize,
          "inputs": inputs, "vae": vae, "posterior": posterior, "cluster": cluster,
          "roundtrip": roundtrip, "degeneracy": degeneracy, "baselines": baselines, "analysis": analysis,
          "zbenchmark": zbenchmark}


def stage_name(args) -> str:
    name = args.stage
    if args.stage in ("train", "benchmark", "summarize", "posterior", "cluster", "roundtrip", "degeneracy",
                      "baselines", "analysis", "zbenchmark"):
        name += f"_dcond{args.dim}"
    if args.stage in ("posterior", "cluster"):
        name += f"_{args.branch}"
    if args.stage == "zbenchmark" and args.weights:
        name += f"_{args.weights_name}"
    if args.stage in ("benchmark", "posterior", "degeneracy", "zbenchmark"):
        name += f"_{args.index:02d}"
    return name


def versions() -> dict:
    out = {}
    for package in PACKAGES:
        try:
            out[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--system", choices=("square_lattice", "square_mirrored", "tase2", "tase2_chiral", "nbse2",
                                             "nbse2_tip", "nbse2_tip4"),
                        required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, choices=(64, 256), default=64)
    parser.add_argument("--branch", choices=("raw", "c6sym"), default="c6sym")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--grid", help="inputs stage: the measured grid in grids.GRIDS "
                                       "(default: nbse2 for NbSe2, 1ttase2_monolayer for TaSe2)")
    parser.add_argument("--stride", type=int, default=1, help="inputs stage, 1T grids: every k-th bias window")
    parser.add_argument("--weights", type=Path, help="zbenchmark: weights of another run (stage name gets --weights-name)")
    parser.add_argument("--weights-name", default="other")
    args = parser.parse_args()
    run = Run(args.system, args.run_dir.resolve())
    record_path = run.root / "provenance" / f"{stage_name(args)}.json"
    if record_path.exists() and json.loads(record_path.read_text())["status"] == "completed":
        print(f"{record_path.stem}: already completed")
        return
    record = {"stage": record_path.stem, "status": "running", "started": time.time(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "hostname": socket.gethostname(),
              "python": platform.python_version(), "packages": versions()}
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    try:
        STAGES[args.stage](run, args)
    except BaseException as error:
        record.update(status="failed", error=repr(error), finished=time.time())
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        raise
    record.update(status="completed", finished=time.time())
    record_path.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
