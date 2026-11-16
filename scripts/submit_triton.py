#!/usr/bin/env python3
"""Submit a run, or the appendix controls, to Slurm on Triton.

    python scripts/submit_triton.py run --system tase2_chiral --run-dir /scratch/work/$USER/runs/tase2_chiral
    python scripts/submit_triton.py run --system square_lattice --run-dir DIR --stages train benchmark
    python scripts/submit_triton.py controls --square-weights W

The defaults are those of the published runs: d_cond = 64; for 1T-TaSe2 every 5th
bias window of the monolayer grid (34 inputs, C6-symmetrized branch); for NbSe2
the 15 inputs of its grid, both branches.

Jobs are chained with afterok, so a failed stage stops everything after it.
Each job loads the PyTorch module, activates the virtual environment of
README.md and puts this checkout's src/ first on PYTHONPATH, so the jobs run
the code next to this script whatever the venv has installed. --dry-run prints
the sbatch commands instead of submitting them.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGES = ("dataset", "train", "benchmark", "experiment")
# Experimental inputs of the published runs: measured grid, bias-window stride, number of inputs, branches
INPUTS = {"tase2": ("1ttase2_monolayer", 5, 34, ("c6sym",)), "tase2_chiral": ("1ttase2_monolayer", 5, 34, ("c6sym",)),
          "nbse2": ("nbse2", 1, 15, ("raw", "c6sym"))}


class Slurm:
    def __init__(self, args, log_dir: Path):
        self.args, self.log_dir, self.jobs = args, log_dir, {}
        log_dir.mkdir(parents=True, exist_ok=True)

    def submit(self, name, command, after=(), gpu=False, hours=1, array=None, cpus=None):
        after = [self.jobs[a] for a in after if a in self.jobs]
        lines = ["set -euo pipefail", "module purge", f"module load {self.args.module}",
                 f"source {shlex.quote(str(self.args.venv))}/bin/activate",
                 "export PYTHONUNBUFFERED=1 MPLBACKEND=Agg USE_TF=0 OMP_NUM_THREADS=1",
                 f"export PYTHONPATH={shlex.quote(str(REPO / 'src'))}", command]
        sbatch = ["sbatch", "--parsable", "--kill-on-invalid-dep=yes", "--job-name", f"fd-{name}",
                  "--output", str(self.log_dir / f"{name}-%A_%a.out"), "--mem", "24G",
                  "--time", f"{hours:02d}:00:00", "--cpus-per-task", str(cpus or (5 if gpu else 2)),
                  "--partition", self.args.gpu_partition if gpu else self.args.cpu_partition]
        if gpu:
            sbatch += ["--gpus", "1"]
        if array:
            sbatch += ["--array", array]
        if after:
            sbatch += ["--dependency", "afterok:" + ":".join(after)]
        sbatch += ["--wrap", "\n".join(lines)]
        if self.args.dry_run:
            self.jobs[name] = f"<{name}>"
            print(shlex.join(sbatch), "\n")
        else:
            self.jobs[name] = subprocess.check_output(sbatch, text=True).strip().split(";")[0]
            print(f"{name}: {self.jobs[name]}", flush=True)


def submit_run(args) -> None:
    slurm = Slurm(args, args.run_dir / "logs")
    experiment = args.system in INPUTS and "experiment" in args.stages
    if experiment:
        grid_name, stride, n_maps, branches = INPUTS[args.system]
        grid_name, stride = args.grid or grid_name, args.stride or stride
        n_maps, branches = args.n_maps or n_maps, args.branches or branches

    def stage(*options):
        grid = ["--grid", grid_name, "--stride", str(stride)] if experiment else []
        return shlex.join(["python", str(REPO / "scripts" / "pipeline.py"), *map(str, options),
                           "--system", args.system, "--run-dir", str(args.run_dir), *grid])

    if "dataset" in args.stages:
        slurm.submit("dataset", stage("dataset"), hours=2, cpus=4)
    for dim in args.dims:
        if "train" in args.stages:
            slurm.submit(f"train{dim}", stage("train", "--dim", dim), ["dataset"], gpu=True, hours=20)
        if "benchmark" in args.stages:
            slurm.submit(f"benchmark{dim}", stage("benchmark", "--dim", dim) + ' --index "$SLURM_ARRAY_TASK_ID"',
                         [f"train{dim}"], gpu=True, hours=4, array="0-3")
            slurm.submit(f"summarize{dim}", stage("summarize", "--dim", dim), [f"benchmark{dim}"])
    if experiment:
        slurm.submit("inputs", stage("inputs"))
        slurm.submit("vae", stage("vae"), ["dataset"], gpu=True)
        for dim in args.dims:
            for branch in branches:
                name = f"posterior{dim}_{branch}"
                slurm.submit(name, stage("posterior", "--dim", dim, "--branch", branch)
                             + ' --index "$SLURM_ARRAY_TASK_ID"', ["inputs", f"train{dim}"], gpu=True,
                             hours=2, array=f"0-{n_maps - 1}")
                slurm.submit(f"cluster{dim}_{branch}", stage("cluster", "--dim", dim, "--branch", branch),
                             [name, "vae"], cpus=4)
    if experiment:   # needs the benchmark draws
        for dim in args.dims:
            slurm.submit(f"roundtrip{dim}", stage("roundtrip", "--dim", dim),
                         [f"summarize{dim}", f"cluster{dim}_c6sym", f"cluster{dim}_raw"], hours=4, cpus=16)


def submit_controls(args) -> None:
    slurm = Slurm(args, REPO / "results" / "paper" / "logs")
    command = shlex.join(["python", str(REPO / "scripts" / "paper" / "controls.py"), "sample",
                          "--weights", str(args.square_weights)]) + ' --index "$SLURM_ARRAY_TASK_ID"'
    slurm.submit("controls_square", command, gpu=True, hours=1, array="0-6")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--venv", type=Path, default=Path("/scratch/work") / Path.home().name / "venvs" / "fermidiffusion")
    parser.add_argument("--module", default="scicomp-pytorch-env/2026.1")
    parser.add_argument("--gpu-partition", default="gpu-v100-32g")
    parser.add_argument("--cpu-partition", default="batch-csl")
    parser.add_argument("--dry-run", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--system", choices=("square_lattice", "tase2", "tase2_chiral", "nbse2"), required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    run.add_argument("--dims", nargs="+", type=int, choices=(64, 256), default=[64])
    run.add_argument("--branches", nargs="+", choices=("raw", "c6sym"), help="default per system, see INPUTS")
    run.add_argument("--grid", help="the measured grid in grids.GRIDS for the inputs (default per system)")
    run.add_argument("--stride", type=int, help="every k-th bias window as an input (default per system)")
    run.add_argument("--n-maps", type=int, help="experimental inputs to sample (default per system)")
    controls = commands.add_parser("controls")
    controls.add_argument("--square-weights", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        args.run_dir = args.run_dir.resolve()
        submit_run(args)
    else:
        submit_controls(args)


if __name__ == "__main__":
    main()
