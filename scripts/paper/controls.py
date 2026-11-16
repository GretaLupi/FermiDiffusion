"""Guidance and shuffled-QPI controls of App. C (square lattice, d_cond = 64, sigma = 0, all test samples).

Conditions: the matched QPI at guidance w = 0, 1, 2, 3, 5, 8 (w = 0 is the
model without QPI, since the null context is zero) and, at w = 3, the QPI of a
test sample from a different Hamiltonian. Test sample i uses the noise of seed
SEED + i in every condition, so the conditions are paired.

    python scripts/paper/controls.py sample --condition w3 --weights W   # GPU
    (or --index N for the N-th of CONDITIONS, as the Slurm array does)
    python scripts/paper/controls.py score       # -> results/paper/controls.json
    python scripts/paper/controls.py roundtrip   # -> results/paper/controls_roundtrip.json (CPU, square lattice)
"""

import argparse
import json

import numpy as np
from scipy.stats import wilcoxon

from common import OUTPUT, REPO, maxmetric, split, targets

SEED = 20261008
SHUFFLE_SEED = 7
GUIDANCE = (0, 1, 2, 3, 5, 8)
CONDITIONS = tuple(f"w{w}" for w in GUIDANCE) + ("shuffled_w3",)
GROUP = {"square": "hamiltonian_id"}     # test samples of one Hamiltonian share this id
ROUNDTRIP_SEED = 30000      # impurity stream of a re-simulated QPI: ROUNDTRIP_SEED + 1000 * condition + sample


def shuffled_order(groups: np.ndarray) -> np.ndarray:
    """A permutation that sends every test sample to a different Hamiltonian."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    while True:
        order = rng.permutation(len(groups))
        if np.all(groups[order] != groups):
            return order


def control_file(system: str, condition: str):
    return OUTPUT / "controls" / f"{system}_{condition}.npz"


def sample(system: str, condition: str, weights, batch_size: int = 10) -> None:
    import torch

    from fermidiffusion.experiment import scale_map
    from fermidiffusion.model import SeededNoise, load_config, load_trained

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = split(system, "test")
    qpis = np.stack([scale_map(q.astype(np.float32)) for q in test["qpi"]])
    shuffled = condition == "shuffled_w3"
    w = 3.0 if shuffled else float(condition[1:])
    order = shuffled_order(np.asarray(test[GROUP[system]])) if shuffled else np.arange(len(qpis))
    seeds = SEED + np.arange(len(qpis))
    config = load_config(REPO / "configs" / "dcond64.json")
    ddpm, noise_model, encoder = load_trained(config, weights, device)
    predictions = np.zeros((len(qpis), 64, 64), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(qpis), batch_size):
            stop = min(start + batch_size, len(qpis))
            context = encoder(torch.from_numpy(qpis[order[start:stop]]).unsqueeze(1).to(device))
            out = ddpm.sample(noise_model, context, w, SeededNoise(seeds[start:stop], ddpm.num_timesteps))
            predictions[start:stop] = out[:, 0].cpu().numpy()
            print(f"{system} {condition}: {stop}/{len(qpis)}", flush=True)
    path = control_file(system, condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, dataset_indices=np.arange(len(qpis)),
                        qpi_indices=order, seeds=seeds, guidance_scale=np.asarray(w),
                        shuffled=np.asarray(shuffled))


def score() -> dict:
    out = {}
    for system in GROUP:
        images = targets(split(system, "test")["fermi"])
        scores = {}
        for condition in CONDITIONS:
            with np.load(control_file(system, condition)) as data:
                predictions, order = data["predictions"], data["qpi_indices"]
            if condition == "shuffled_w3":
                scores["shuffled_own"] = [maxmetric(p, images[i]) for i, p in enumerate(predictions)]
                scores["shuffled_given"] = [maxmetric(p, images[order[i]]) for i, p in enumerate(predictions)]
            else:
                scores[condition] = [maxmetric(p, images[i]) for i, p in enumerate(predictions)]
        scores = {key: np.asarray(value) for key, value in scores.items()}
        stats = {key: {"mean": float(v.mean()), "sem": float(v.std(ddof=1) / np.sqrt(len(v)))}
                 for key, v in scores.items()}
        stats["p_w3_vs_w0"] = float(wilcoxon(scores["w3"], scores["w0"]).pvalue)
        stats["p_w1_vs_w3"] = float(wilcoxon(scores["w1"], scores["w3"]).pvalue)
        stats["p_w3_vs_shuffled_own"] = float(wilcoxon(scores["w3"], scores["shuffled_own"]).pvalue)
        stats["p_w3_vs_shuffled_given"] = float(wilcoxon(scores["w3"], scores["shuffled_given"]).pvalue)
        out[system] = {"stats": stats, "scores": {k: v.tolist() for k, v in scores.items()}}
        print(system, {k: round(v["mean"], 3) if isinstance(v, dict) else round(v, 4) for k, v in stats.items()})
    (OUTPUT / "controls.json").write_text(json.dumps(out) + "\n")
    return out


def roundtrip(workers: int | None = None) -> dict:
    """Round-trip r of the square-lattice control draws, as fermidiffusion.square_roundtrip
    does for the benchmark draws (same library, forward model and r): each prediction is
    matched to the library, the QPI of the match is simulated with new impurity
    configurations and correlated with the QPI of the sample itself. For the shuffled
    condition it is also correlated with the QPI the model was given."""
    from fermidiffusion import square_roundtrip as rt

    qpi = split("square", "test")["qpi"]

    def task(library, pool):
        r = {}
        for c, condition in enumerate(CONDITIONS):
            with np.load(control_file("square", condition)) as data:
                predictions, order = data["predictions"], data["qpi_indices"]
            matches = [library.match(p)[0] for p in predictions]
            simulated = pool.map(rt.simulated_qpi, [library.job(m, ROUNDTRIP_SEED + 1000 * c + i)
                                                    for i, m in enumerate(matches)])
            own = [rt.corr(q, qpi[i]) for i, q in enumerate(simulated)]
            if condition == "shuffled_w3":
                r["shuffled_own"] = own
                r["shuffled_given"] = [rt.corr(q, qpi[order[i]]) for i, q in enumerate(simulated)]
            else:
                r[condition] = own
            print(f"square {condition}: median r {np.median(own):.3f}", flush=True)
        return {"library_size": len(library.entries), "top_k": rt.TOP_K, "r": r}

    result = rt._with_pool(workers, task)
    stats = {key: dict(zip(("q25", "median", "q75"), np.percentile(v, [25, 50, 75]).tolist()))
             for key, v in result["r"].items()}
    out = {"system": "square", "seed": ROUNDTRIP_SEED, "library_size": result["library_size"],
           "top_k": result["top_k"], "stats": stats, "r": result["r"]}
    (OUTPUT / "controls_roundtrip.json").write_text(json.dumps(out) + "\n")
    print({key: round(v["median"], 3) for key, v in out["stats"].items()})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("sample")
    run.add_argument("--system", choices=tuple(GROUP), default="square")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--condition", choices=CONDITIONS)
    which.add_argument("--index", type=int, choices=range(len(CONDITIONS)))
    run.add_argument("--weights", required=True, help="directory with the d_cond = 64 checkpoint")
    commands.add_parser("score")
    commands.add_parser("roundtrip").add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.system, args.condition or CONDITIONS[args.index], args.weights)
    elif args.command == "roundtrip":
        roundtrip(args.workers)
    else:
        score()


if __name__ == "__main__":
    main()
