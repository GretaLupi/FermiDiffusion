"""Benchmark statistics of the appendix: the benchmark table, reference values and the
band-position table, for the square lattice (mirror pairs, scored against the nearer of
the two valid Fermi surfaces) and 1T-TaSe2 (chiral model), d_cond = 64. The NbSe2 rows,
whose run has two maps per Fermi surface, come from scripts/nbse2_tip/paper_numbers.py.

    python scripts/paper/statistics.py      # -> results/paper/statistics.json
"""

import json

import numpy as np
from scipy.stats import wilcoxon

from common import (DEGENERATE, OUTPUT, RUNS, SIGMA_TAGS, band_quantile, draws as stored_draws, item_means, maxmetric,
                    nearer_maxmetric, partner, score, split, targets)

MID, EDGE = 0.15, 0.35      # mid-band |q - 0.5| < MID, band edges |q - 0.5| > EDGE
WIDTH_THRESHOLD = 0.02      # fixed before comparing the two widths
SYSTEMS = ("square_mirrored", "tase2_chiral")     # NbSe2 (two maps per target): scripts/nbse2_tip/paper_numbers.py


def draws(system: str, dim: int = 64, tag: str = "0") -> dict:
    """Stored draws, with MaxMetric against the nearer valid answer for a degenerate family."""
    archive = stored_draws(system, dim, tag)
    archive["maxmetric"] = nearer_maxmetric(system, archive)
    return archive


def one_pixel(target: np.ndarray) -> float:
    return 0.5 * (maxmetric(np.roll(target, 1, 0), target) + maxmetric(np.roll(target, 1, 1), target))


def system_statistics(system: str) -> dict:
    test, train = split(system, "test"), split(system, "train")
    images = targets(test["fermi"])
    n = len(images)
    pairs = np.full((n, n), np.nan)
    degenerate = system in DEGENERATE
    mirrors = partner(images) if degenerate else None
    for i in range(n):
        for j in range(n):
            if degenerate and test["pair_id"][i] == test["pair_id"][j]:
                continue            # the same Hamiltonian or its mirror partner
            if i != j:
                pairs[i, j] = maxmetric(images[i], images[j])
                if degenerate:
                    pairs[i, j] = max(pairs[i, j], maxmetric(images[i], mirrors[j]))
    ceiling = np.array([one_pixel(t) for t in images])
    mean_surface = targets(train["fermi"]).mean(axis=0)
    items = item_means(draws(system))
    quantile = band_quantile(system, test)
    distance = np.abs(quantile - 0.5)

    def subset(rows):
        return {"n": int(len(rows)), "floor": float(np.nanmean(pairs[np.ix_(rows, rows)])),
                "model": float(items[rows].mean()), "one_pixel": float(ceiling[rows].mean())}

    benchmark = {}
    dims = [dim for dim in (64, 256) if (RUNS[system] / f"dcond{dim}" / "benchmark").exists()]
    for dim in dims:
        for tag in SIGMA_TAGS:
            values = draws(system, dim, tag)["maxmetric"]
            benchmark[f"dcond{dim}_sigma{tag}"] = {
                "mean": float(values.mean()), "median": float(np.median(values)),
                "p05": float(np.percentile(values, 5)), "p95": float(np.percentile(values, 95))}
    # Gains are differences of the means over all draws; the test pairs the
    # per-sample means, since the 300 draws come from only n test samples.
    widths = {}
    for tag in SIGMA_TAGS if 256 in dims else ():
        small, large = draws(system, 64, tag), draws(system, 256, tag)
        widths[f"sigma{tag}"] = {
            "gain": float(large["maxmetric"].mean() - small["maxmetric"].mean()),
            "paired_wilcoxon_p": float(wilcoxon(item_means(small), item_means(large)).pvalue)}
    if widths:
        widths["mean_gain_over_sigma"] = float(np.mean([widths[f"sigma{t}"]["gain"] for t in SIGMA_TAGS]))
        widths["threshold"] = WIDTH_THRESHOLD
    return {
        "benchmark": benchmark,
        "reference": {"floor": float(np.nanmean(pairs)),
                      "mean_surface": float(np.mean([score(system, mean_surface, t) for t in images])),
                      "one_pixel": float(ceiling.mean()),
                      "fraction_above_0.8": float(np.mean(items > 0.8)),
                      "fraction_below_0.3": float(np.mean(items < 0.3))},
        "band_position": {"all": subset(np.arange(n)),
                          "mid_band": subset(np.flatnonzero(distance < MID)),
                          "band_edges": subset(np.flatnonzero(distance > EDGE)),
                          "per_item": {"band_quantile": quantile.tolist(), "model": items.tolist(),
                                       "one_pixel": ceiling.tolist()}},
        "widths": widths,
    }


def main() -> None:
    result = {system: system_statistics(system) for system in SYSTEMS}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "statistics.json").write_text(json.dumps(result, indent=1) + "\n")
    for system in SYSTEMS:
        print(system, json.dumps(result[system]["reference"], indent=1))
        print(system, {k: v for k, v in result[system]["band_position"].items() if k != "per_item"})


if __name__ == "__main__":
    main()
