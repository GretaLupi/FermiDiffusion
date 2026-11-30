#!/usr/bin/env python3
"""Submit the mirrored square-lattice run to Slurm on Triton, chained with afterok.

    python scripts/mirrored/submit_mirrored.py --run-dir /scratch/work/$USER/runs/square_mirrored [--stages ...] [--dry-run]

dataset (CPU) -> train (GPU, d_cond = 64, the paper's config) -> benchmark (GPU array 0-8) and degeneracy
(GPU array 0-7) -> roundtrip (CPU) and baselines (GPU) -> analysis (CPU). Same module, venv and
PYTHONPATH handling as scripts/submit_triton.py.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from submit_triton import Slurm  # noqa: E402

STAGES = ("dataset", "train", "benchmark", "degeneracy", "roundtrip", "baselines", "analysis")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--after", nargs="*", default=[], help="job ids the first submitted stage waits for")
    parser.add_argument("--venv", type=Path, default=Path("/scratch/work") / Path.home().name / "venvs" / "fermidiffusion")
    parser.add_argument("--module", default="scicomp-pytorch-env/2026.1")
    parser.add_argument("--gpu-partition", default="gpu-v100-32g")
    parser.add_argument("--cpu-partition", default="batch-csl")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    slurm = Slurm(args, args.run_dir / "logs")
    for i, job in enumerate(args.after):
        slurm.jobs[f"external{i}"] = job
    external = [f"external{i}" for i in range(len(args.after))]

    def stage(*options):
        return shlex.join(["python", str(REPO / "scripts" / "pipeline.py"), *map(str, options),
                           "--system", "square_mirrored", "--run-dir", str(args.run_dir), "--dim", "64"])

    array = ' --index "$SLURM_ARRAY_TASK_ID"'
    if "dataset" in args.stages:
        slurm.submit("dataset", stage("dataset"), external, hours=3, cpus=16)
    if "train" in args.stages:
        slurm.submit("train64", stage("train"), ["dataset"] + external, gpu=True, hours=30)
    if "benchmark" in args.stages:
        slurm.submit("benchmark64", stage("benchmark") + array, ["train64"] + external, gpu=True, hours=4, array="0-8")
    if "degeneracy" in args.stages:
        slurm.submit("degeneracy64", stage("degeneracy") + array, ["train64"] + external, gpu=True, hours=4,
                     array="0-7")
    after_sampling = ["benchmark64", "degeneracy64"] + external
    if "roundtrip" in args.stages:
        slurm.submit("roundtrip64", stage("roundtrip"), after_sampling, hours=6, cpus=16)
    if "baselines" in args.stages:
        slurm.submit("baselines64", stage("baselines"), after_sampling, gpu=True, hours=6, cpus=8)
    if "analysis" in args.stages:
        slurm.submit("analysis64", stage("analysis"), ["roundtrip64", "baselines64"] + external, hours=2, cpus=4)


if __name__ == "__main__":
    main()
