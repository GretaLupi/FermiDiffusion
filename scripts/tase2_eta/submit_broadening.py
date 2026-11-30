#!/usr/bin/env python3
"""Submit the GPU stage of the TaSe2 energy-resolution test (fermidiffusion.tase2.broadening) to Slurm on Triton.

    python scripts/tase2_eta/submit_broadening.py --out-dir /scratch/work/$USER/runs/tase2_eta \
        --weights /scratch/work/$USER/runs/tase2_eta/weights [--dry-run]

One GPU array task per broadened eta (indices 1 to 9 of ETAS; eta = 1 meV uses the stored benchmark draws),
each 300 draws at sigma = 0 with the chiral TaSe2 d_cond = 64 model. The inputs come from the CPU stage
(``broadening inputs``), copied into OUT/inputs; ``--weights`` holds noise_model.pth and encoder.pth. Same module,
venv and PYTHONPATH handling as scripts/submit_triton.py.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
from submit_triton import Slurm  # noqa: E402

from fermidiffusion.tase2.broadening import ETAS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--venv", type=Path, default=Path("/scratch/work") / Path.home().name / "venvs" / "fermidiffusion")
    parser.add_argument("--module", default="scicomp-pytorch-env/2026.1")
    parser.add_argument("--gpu-partition", default="gpu-v100-32g")
    parser.add_argument("--cpu-partition", default="batch-csl")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    slurm = Slurm(args, args.out_dir / "logs")
    command = shlex.join(["python", "-m", "fermidiffusion.tase2.broadening", "sample", "--out-dir", str(args.out_dir),
                          "--weights", str(args.weights), "--config", str(REPO / "configs" / "dcond64.json")])
    slurm.submit("eta64", command + ' --index "$SLURM_ARRAY_TASK_ID"', gpu=True, hours=3,
                 array=f"1-{len(ETAS) - 1}")


if __name__ == "__main__":
    main()
