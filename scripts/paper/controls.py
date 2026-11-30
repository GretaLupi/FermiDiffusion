"""Guidance and shuffled-QPI controls (d_cond = 64, sigma = 0, all test samples; for the mirrored square
lattice, system square_mirrored, the 300 test samples of its noise benchmark, scored against the nearer of
the two valid Fermi surfaces, and the shuffled QPI comes from a different mirror pair).

Conditions: the matched QPI at guidance w = 0, 1, 2, 3, 5, 8 (w = 0 is the
model without QPI, since the null context is zero) and, at w = 3, the QPI of a
test sample from a different Hamiltonian. Test sample i uses the noise of seed
SEED + i in every condition, so the conditions are paired.

    python scripts/paper/controls.py sample --system square_mirrored --condition w3 --weights W   # GPU
    (or --index N for the N-th of CONDITIONS, as the Slurm array does)
    python scripts/paper/controls.py score       # -> results/paper/controls.json
    python scripts/paper/controls.py roundtrip   # -> results/paper/controls_roundtrip_square_mirrored.json (CPU)
"""

import argparse
import json

import numpy as np
from scipy.stats import wilcoxon

from common import OUTPUT, REPO, RUNS, score as score_draw, split, targets

SEED = 20261008
SHUFFLE_SEED = 7
GUIDANCE = (0, 1, 2, 3, 5, 8)
CONDITIONS = tuple(f"w{w}" for w in GUIDANCE) + ("shuffled_w3",)
GROUP = {"square_mirrored": "pair_id"}     # test samples of one mirror pair share this id
SYSTEMS = tuple(GROUP)
ROUNDTRIP_SEED = 30000      # impurity stream of a re-simulated QPI: ROUNDTRIP_SEED + 1000 * condition + sample


def shuffled_order(groups: np.ndarray) -> np.ndarray:
    """A permutation that sends every test sample to a different Hamiltonian."""
    rng = np.random.default_rng(SHUFFLE_SEED)
    while True:
        order = rng.permutation(len(groups))
        if np.all(groups[order] != groups):
            return order


def test_items(system: str, n: int) -> np.ndarray:
    """Test samples the controls use: all of them, or the 300 of the noise benchmark (square_mirrored)."""
    if system == "square_mirrored":
        from fermidiffusion.square_mirrored import benchmark_job
        return benchmark_job(1, n)[1]
    return np.arange(n)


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
    items = test_items(system, len(qpis))
    order = items[shuffled_order(np.asarray(test[GROUP[system]])[items])] if shuffled else items
    seeds = SEED + items
    config = load_config(REPO / "configs" / "dcond64.json")
    ddpm, noise_model, encoder = load_trained(config, weights, device)
    predictions = np.zeros((len(items), 64, 64), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            stop = min(start + batch_size, len(items))
            context = encoder(torch.from_numpy(qpis[order[start:stop]]).unsqueeze(1).to(device))
            out = ddpm.sample(noise_model, context, w, SeededNoise(seeds[start:stop], ddpm.num_timesteps))
            predictions[start:stop] = out[:, 0].cpu().numpy()
            print(f"{system} {condition}: {stop}/{len(items)}", flush=True)
    path = control_file(system, condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, predictions=predictions, dataset_indices=items,
                        qpi_indices=order, seeds=seeds, guidance_scale=np.asarray(w),
                        shuffled=np.asarray(shuffled))


def score() -> dict:
    out = {}
    for system in SYSTEMS:
        if not control_file(system, CONDITIONS[0]).exists():
            continue
        images = targets(split(system, "test")["fermi"])
        scores = {}
        for condition in CONDITIONS:
            with np.load(control_file(system, condition)) as data:
                predictions, order, items = data["predictions"], data["qpi_indices"], data["dataset_indices"]
            if condition == "shuffled_w3":
                scores["shuffled_own"] = [score_draw(system, p, images[i]) for i, p in zip(items, predictions)]
                scores["shuffled_given"] = [score_draw(system, p, images[i]) for i, p in zip(order, predictions)]
            else:
                scores[condition] = [score_draw(system, p, images[i]) for i, p in zip(items, predictions)]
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


def roundtrip(workers: int | None = None, system: str = "square_mirrored") -> dict:
    """Round-trip r of the square-lattice control draws, as fermidiffusion.square_roundtrip
    does for the benchmark draws (same library, forward model and r): each prediction is
    matched to the library, the QPI of the match is simulated with new impurity
    configurations and correlated with the QPI of the sample itself. For the shuffled
    condition it is also correlated with the QPI the model was given. For square_mirrored the
    library is the mirrored one of fermidiffusion.square_mirrored (same matching rule)."""
    from fermidiffusion import square_roundtrip as rt

    qpi = split(system, "test")["qpi"]

    def task(library, pool):
        r = {}
        for c, condition in enumerate(CONDITIONS):
            with np.load(control_file(system, condition)) as data:
                predictions, order, items = data["predictions"], data["qpi_indices"], data["dataset_indices"]
            matches = [library.match(p)[0] for p in predictions]
            simulated = pool.map(rt.simulated_qpi, [library.job(m, ROUNDTRIP_SEED + 1000 * c + int(i))
                                                    for i, m in zip(items, matches)])
            own = [rt.corr(q, qpi[i]) for i, q in zip(items, simulated)]
            if condition == "shuffled_w3":
                r["shuffled_own"] = own
                r["shuffled_given"] = [rt.corr(q, qpi[i]) for i, q in zip(order, simulated)]
            else:
                r[condition] = own
            print(f"{system} {condition}: median r {np.median(own):.3f}", flush=True)
        return {"library_size": len(library.entries), "top_k": rt.TOP_K, "r": r}

    if system == "square_mirrored":
        import os

        from fermidiffusion import square_mirrored as sm
        executor, pool = sm._pool(workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
        with executor:
            result = task(sm.MirroredLibrary(pool), pool)
    else:
        result = rt._with_pool(workers, task)
    stats = {key: dict(zip(("q25", "median", "q75"), np.percentile(v, [25, 50, 75]).tolist()))
             for key, v in result["r"].items()}
    out = {"system": system, "seed": ROUNDTRIP_SEED, "library_size": result["library_size"],
           "top_k": result["top_k"], "stats": stats, "r": result["r"]}
    name = "controls_roundtrip.json" if system == "square" else f"controls_roundtrip_{system}.json"
    (OUTPUT / name).write_text(json.dumps(out) + "\n")
    print({key: round(v["median"], 3) for key, v in out["stats"].items()})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("sample")
    run.add_argument("--system", choices=SYSTEMS, required=True)
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--condition", choices=CONDITIONS)
    which.add_argument("--index", type=int, choices=range(len(CONDITIONS)))
    run.add_argument("--weights", required=True, help="directory with the d_cond = 64 checkpoint")
    commands.add_parser("score")
    trip = commands.add_parser("roundtrip")
    trip.add_argument("--workers", type=int)
    trip.add_argument("--system", choices=SYSTEMS, default="square_mirrored")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.system, args.condition or CONDITIONS[args.index], args.weights)
    elif args.command == "roundtrip":
        roundtrip(args.workers, args.system)
    else:
        score()


if __name__ == "__main__":
    main()
