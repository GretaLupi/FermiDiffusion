#!/usr/bin/env python3
"""Controls for the nbse2_tip run that need no GPU.

    python scripts/nbse2_tip/controls.py old-roundtrip [--workers N]
        the round trip of the nbse2 model's measured-map draws (results/nbse2, c6sym, 10 draws per map) with the
        tip forward model at every candidate height: how much r the forward model alone gains, without retraining
        -> results/nbse2_tip/controls/nbse2_model_roundtrip.json
    python scripts/nbse2_tip/controls.py gate
        why the dataset fails the adjacent-energy gate (0.4): the gate with each map's radial profile removed, and
        whether a map's energy is recovered from the other copy of its Hamiltonian (other height and impurities)
        -> results/nbse2_tip/dataset/gate_diagnostic.json

In this repository both commands also read the earlier NbSe2 run without the tip (results/nbse2), which is not
included; their outputs, with the values of that run (for instance the gate of 0.32 without the tip), are stored.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "nbse2_tip" / "controls"


def old_roundtrip(workers: int | None) -> Path:
    from fermidiffusion.nbse2.roundtrip import Library, _with_pool
    from fermidiffusion.nbse2.tip import experiment_roundtrip

    posterior = REPO / "results" / "nbse2" / "dcond64" / "experiment" / "c6sym" / "posterior.npz"
    result = _with_pool(workers, lambda pool: experiment_roundtrip(posterior, Library(pool), pool))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "nbse2_model_roundtrip.json"
    path.write_text(json.dumps({"posterior": str(posterior.relative_to(REPO)), **result}) + "\n")
    return path


def gate() -> Path:
    import numpy as np

    from fermidiffusion.metrics import adjacent_energy_correlation
    from fermidiffusion.nbse2.experiment import masks

    _, band = masks(64)
    axis = np.linspace(-1, 1, 64)
    ring = np.round(np.hypot(*np.meshgrid(axis, axis, indexing="ij")) / (axis[1] - axis[0])).astype(int)

    def angular(x):
        v = np.bincount(ring[band], x[band]) / np.maximum(np.bincount(ring[band]), 1)
        return np.where(band, x - v[np.minimum(ring, len(v) - 1)], 0.0)

    def unit(x):
        x = x[:, band].astype(float)
        x = x - x.mean(1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    new = dict(np.load(REPO / "results" / "nbse2_tip" / "dataset" / "train.npz"))
    old = dict(np.load(REPO / "results" / "nbse2" / "dataset" / "train.npz"))
    c0 = new["copy"] == 0
    out = {"gate_as_defined": {"nbse2": adjacent_energy_correlation(old["qpi"], old["model_seed"], old["energy_eV"]),
                               "nbse2_tip": adjacent_energy_correlation(new["qpi"][c0], new["model_seed"][c0],
                                                                        new["energy_eV"][c0])},
           "gate_radial_profile_removed": {
               "nbse2": adjacent_energy_correlation(np.array([angular(x) for x in old["qpi"].astype(float)]),
                                                    old["model_seed"], old["energy_eV"]),
               "nbse2_tip": adjacent_energy_correlation(np.array([angular(x) for x in new["qpi"][c0].astype(float)]),
                                                        new["model_seed"][c0], new["energy_eV"][c0])}}
    exact, near, n = 0, 0, 0
    for s in np.unique(new["model_seed"]):
        a = np.flatnonzero((new["model_seed"] == s) & c0)
        b = np.flatnonzero((new["model_seed"] == s) & ~c0)
        a, b = a[np.argsort(new["energy_eV"][a])], b[np.argsort(new["energy_eV"][b])]
        best = (unit(new["qpi"][a]) @ unit(new["qpi"][b]).T).argmax(1)
        exact += int(np.sum(best == np.arange(len(a))))
        near += int(np.sum(np.abs(best - np.arange(len(a))) <= 1))
        n += len(a)
    out["energy_from_other_copy"] = {"same_energy": exact / n, "within_one_step": near / n, "chance": 1 / 8, "maps": n}
    path = REPO / "results" / "nbse2_tip" / "dataset" / "gate_diagnostic.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    old = commands.add_parser("old-roundtrip")
    old.add_argument("--workers", type=int)
    commands.add_parser("gate")
    args = parser.parse_args()
    print(old_roundtrip(args.workers) if args.command == "old-roundtrip" else gate())


if __name__ == "__main__":
    main()
