#!/usr/bin/env python3
"""The tip model's figures for the manuscript (run nbse2_tip), with the paper's titles.

    python scripts/nbse2_tip/paper_figures.py      # -> figures/nbse2_tip/paper/

fig4_nbse2_tip        Fig. 4 (paper_figures.benchmark_figure), with the range of the measured biases shaded in (f)
fig6_experiment_tip   Fig. 6 over the whole bias range (50, 140, 230 and 320 mV shown, no working window), the cut of
                      all 200 draws of every map and the random cuts of the nbse2_tip dataset (compare.py figures)
figA_*_tip            the appendix figures that show NbSe2 results (scripts/paper/figures.py: training, examples,
                      all measured inputs) with nbse2_tip in place of nbse2, next to the paper's square lattice and
                      chiral 1T-TaSe2

Needs compare.py prepare and records for nbse2_tip (round-trip examples, cut_energy.json, all_draw_cuts.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "paper"), str(REPO / "src")]
RUN = REPO / "results" / "nbse2_tip"
OUT = REPO / "figures" / "nbse2_tip" / "paper"


def main() -> None:
    import common
    import paper_figures as pf
    from style import set_style

    plt = set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(RUN / "experiment" / "inputs.npz") as data:
        bias = data["bias_mV"]
    window = (float(bias.min()), float(bias.max()))
    print(json.dumps(pf.benchmark_figure(plt, RUN, r"NbSe$_2$", OUT / "fig4_nbse2_tip", measured_window=window)))

    pf.EXPERIMENTS = pf.EXPERIMENTS + ((RUN.name, r"1H-NbSe$_2$", (50, 140, 230, 320), None, None),)
    pf.EXPERIMENT_FIGURES[RUN.name] = ("fig6_experiment_tip", (-290.0, 600.0), (300.0, 230.0, "right"),
                                       (398.0, 0.24, "right"))
    pf.CUT_ENERGY = RUN / "dcond64" / "cut_energy.json"     # random cuts against this run's dataset
    load = pf.load_experiment

    def load_all_draws(run):        # the selected cut of all 200 draws of every map, as the paper's Fig. 6
        data = load(run)
        draws = json.loads((RUN / "dcond64" / "experiment" / "c6sym" / "all_draw_cuts.json").read_text())
        assert np.allclose([d["bias_mV"] for d in draws], data["bias"])
        data["energy"] = [1e3 * np.asarray(d["matched_energy_eV"]) for d in draws]
        return data

    pf.load_experiment = load_all_draws
    print(json.dumps(pf.experiment_figure(plt, RUN.name, OUT)))
    pf.load_experiment = load

    common.RUNS["nbse2"] = RUN                  # figures.py reads every NbSe2 result through RUNS["nbse2"]
    import figures
    figures.FIGURES = OUT
    for make, name in ((figures.training_figure, "figA_training"), (figures.examples_figure, "figA_examples"),
                       (figures.experiment_figure, "figA_experiment")):
        make()
        (OUT / f"{name}.pdf").replace(OUT / f"{name}_tip.pdf")
    print("figures in", OUT)


if __name__ == "__main__":
    main()
