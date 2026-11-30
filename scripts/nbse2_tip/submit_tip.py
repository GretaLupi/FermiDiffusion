#!/usr/bin/env python3
"""Submit the nbse2_tip run (fermidiffusion.nbse2.tip) to Slurm on Triton, chained with afterok.

    python scripts/nbse2_tip/submit_tip.py --run-dir /scratch/work/$USER/runs/nbse2_tip [--stages ...] [--after JOB] [--dry-run]

dataset (CPU) -> train (GPU, d_cond = 64, the paper's config) -> benchmark (GPU array 0-3) -> summarize, and
zbenchmark (GPU array over the fixed tip heights); inputs (from the measured grid, as for nbse2) and vae ->
posterior (c6sym, GPU array 0-14) -> cluster -> roundtrip (CPU, after the benchmark). Same module, venv and
PYTHONPATH handling as scripts/submit_triton.py.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
from submit_triton import Slurm  # noqa: E402

from fermidiffusion.nbse2.tip import FIXED_HEIGHTS  # noqa: E402

STAGES = ("dataset", "train", "benchmark", "zbenchmark", "experiment", "roundtrip")
N_MAPS = 15


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--after", nargs="*", default=[], help="job ids the first submitted stages wait for")
    parser.add_argument("--venv", type=Path, default=Path("/scratch/work") / Path.home().name / "venvs" / "fermidiffusion")
    parser.add_argument("--module", default="scicomp-pytorch-env/2026.1")
    parser.add_argument("--gpu-partition", default="gpu-v100-32g")
    parser.add_argument("--cpu-partition", default="batch-csl")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--nbse2-weights", type=Path, help="zbenchmark: also run the nbse2 model with these weights")
    parser.add_argument("--system", choices=("nbse2_tip", "nbse2_tip4"), default="nbse2_tip")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    slurm = Slurm(args, args.run_dir / "logs")
    for i, job in enumerate(args.after):
        slurm.jobs[f"external{i}"] = job
    external = [f"external{i}" for i in range(len(args.after))]

    def stage(*options):
        return shlex.join(["python", str(REPO / "scripts" / "pipeline.py"), *map(str, options),
                           "--system", args.system, "--run-dir", str(args.run_dir), "--dim", "64"])

    array = ' --index "$SLURM_ARRAY_TASK_ID"'
    if "dataset" in args.stages:
        slurm.submit("dataset", stage("dataset"), external, hours=2, cpus=16)
    if "train" in args.stages:
        slurm.submit("train64", stage("train"), ["dataset"] + external, gpu=True, hours=20)
    trained = ["train64"] + external
    if "benchmark" in args.stages:
        slurm.submit("benchmark64", stage("benchmark") + array, trained, gpu=True, hours=4, array="0-3")
        slurm.submit("summarize64", stage("summarize"), ["benchmark64"] + external)
    if "zbenchmark" in args.stages:
        slurm.submit("zbenchmark64", stage("zbenchmark") + array, trained, gpu=True, hours=3,
                     array=f"0-{len(FIXED_HEIGHTS) - 1}")
        if args.nbse2_weights:   # the current nbse2 model on the same fixed-height inputs (needs only the dataset)
            slurm.submit("zbenchmark64_nbse2", stage("zbenchmark", "--weights", args.nbse2_weights, "--weights-name",
                                                     "nbse2") + array, ["dataset"] + external, gpu=True, hours=3,
                         array=f"0-{len(FIXED_HEIGHTS) - 1}")
    if "experiment" in args.stages:
        slurm.submit("inputs", stage("inputs"), external)
        slurm.submit("vae", stage("vae"), ["dataset"] + external, gpu=True)
        slurm.submit("posterior64_c6sym", stage("posterior", "--branch", "c6sym") + array, ["inputs"] + trained,
                     gpu=True, hours=2, array=f"0-{N_MAPS - 1}")
        slurm.submit("cluster64_c6sym", stage("cluster", "--branch", "c6sym"), ["posterior64_c6sym", "vae"] + external,
                     cpus=4)
    if "roundtrip" in args.stages:
        slurm.submit("roundtrip64", stage("roundtrip"), ["summarize64", "cluster64_c6sym"] + external, hours=6, cpus=32)


if __name__ == "__main__":
    main()
