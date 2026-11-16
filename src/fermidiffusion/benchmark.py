"""Test-set benchmark: MaxMetric of single draws versus QPI noise sigma.

For each sigma, 300 draws cycle through the test samples (index i % n_test).
The scaled test QPI is perturbed as c -> c (1 + sigma m) + sigma a and scaled
again; sigma = 5 leaves essentially pure noise. One file per sigma holds the
QPIs, targets and predictions, so the summary never needs the model.

    python -m fermidiffusion.benchmark sample --config configs/dcond64.json \
        --weights W --test test.npz --sigma-index 0 --output-dir OUT      # GPU
    python -m fermidiffusion.benchmark summarize --output-dir OUT --system square_lattice
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import maxmetric

SIGMAS = (0.0, 0.05, 0.1, 5.0)
TAGS = ("0", "0p05", "0p1", "5")
N_DRAWS = 300
BATCH_SIZE = 10
SEED = 20260818
SYSTEMS = ("square_lattice", "tase2", "tase2_chiral", "nbse2")


def draw_file(output_dir, sigma_index: int) -> Path:
    return Path(output_dir) / f"maxmetric_sigma_{TAGS[sigma_index]}.npz"


def sample(config: dict, weights, test_path, sigma_index: int, output_dir) -> Path:
    import torch

    from .data import load_split, perturb_qpi, prepare_target, to_unit_range
    from .model import GlobalNoise, load_trained

    if not torch.cuda.is_available():
        raise RuntimeError("the benchmark samples on a GPU")
    device = torch.device("cuda")
    sigma = SIGMAS[sigma_index]
    test = load_split(test_path)
    indices = np.arange(N_DRAWS) % len(test["qpi"])
    targets = np.stack([prepare_target(torch.from_numpy(test["fermi"][i].astype(np.float32))).numpy()
                        for i in indices]).astype(np.float32)
    generator = torch.Generator().manual_seed(SEED + 100000 * sigma_index)
    qpis = np.stack([perturb_qpi(to_unit_range(torch.from_numpy(test["qpi"][i].astype(np.float32))),
                                 sigma, generator).numpy() for i in indices]).astype(np.float32)

    ddpm, noise_model, encoder = load_trained(config, weights, device)
    torch.manual_seed(SEED + 1000000 * sigma_index)
    torch.cuda.manual_seed_all(SEED + 1000000 * sigma_index)
    predictions = []
    with torch.no_grad():
        for start in range(0, N_DRAWS, BATCH_SIZE):
            qpi = torch.from_numpy(qpis[start:start + BATCH_SIZE, None]).to(device)
            out = ddpm.sample(noise_model, encoder(qpi), config["sampling"]["guidance_scale"],
                              GlobalNoise())
            predictions.append(out[:, 0].cpu().numpy().astype(np.float32))
            print(f"sigma={sigma:g}: {start + len(qpi)}/{N_DRAWS}", flush=True)
    predictions = np.concatenate(predictions)
    path = draw_file(output_dir, sigma_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, targets=targets, qpis=qpis,
                        dataset_indices=indices,
                        maxmetric=np.asarray([maxmetric(p, t) for p, t in zip(predictions, targets)]),
                        sigma=np.asarray(sigma), guidance_scale=np.asarray(config["sampling"]["guidance_scale"]),
                        seed=np.asarray(SEED))
    return path


def summary(output_dir, system: str) -> dict:
    """Mean, median and spread of MaxMetric per sigma, from the stored draws."""
    rows = []
    for index, sigma in enumerate(SIGMAS):
        with np.load(draw_file(output_dir, index)) as archive:
            predictions, targets, values = archive["predictions"], archive["targets"], archive["maxmetric"]
        assert np.array_equal([maxmetric(p, t) for p, t in zip(predictions, targets)], values)
        rows.append({"sigma": sigma, "n": len(values), "mean": float(values.mean()),
                     "median": float(np.median(values)), "std": float(values.std(ddof=1)),
                     "p05": float(np.percentile(values, 5)), "p95": float(np.percentile(values, 95))})
    return {"system": system, "draws_per_sigma": N_DRAWS, "seed": SEED, "rows": rows}


def summarize(output_dir, system: str) -> dict:
    """Write summary.json next to the draws."""
    result = summary(output_dir, system)
    (Path(output_dir) / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    from .model import load_config

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("sample")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--weights", type=Path, required=True)
    run.add_argument("--test", type=Path, required=True)
    run.add_argument("--sigma-index", type=int, choices=range(len(SIGMAS)), required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--output-dir", type=Path, required=True)
    summary.add_argument("--system", choices=SYSTEMS, required=True)
    args = parser.parse_args()
    if args.command == "sample":
        sample(load_config(args.config), args.weights, args.test, args.sigma_index, args.output_dir)
    else:
        print(json.dumps(summarize(args.output_dir, args.system)["rows"], indent=2))


if __name__ == "__main__":
    main()
