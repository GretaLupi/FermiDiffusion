#!/usr/bin/env python3
"""Did the Star of David actually form?

Compares the seeded input geometry with the relaxed one. Uses only the standard
library so it runs on a bare cluster python3.

The test. In undistorted 1T every Ta has six neighbours at exactly a = 3.510 A,
so the nearest-neighbour distribution is a single spike. In the Star of David the
12 outer Ta of each cluster pull in toward the centre, splitting that spike into
short intra-cluster bonds and long inter-cluster ones. So:

    star formed  <=>  the NN distances SPREAD, and the contraction exceeds the
                      0.10 / 0.20 A seed we put in by hand

If the relaxation merely gives the seed back (or undoes it), the star is not
stable at this level of theory and the whole approach needs rethinking.
"""
import math
import os
import sys

A_IDEAL = 3.50985


def read_cell(path):
    lines = open(path).read().splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith("CELL_PARAMETERS"):
            v = []
            for k in range(1, 4):
                v.append([float(x) for x in lines[i + k].split()[:3]])
            return v
    sys.exit(f"no CELL_PARAMETERS in {path}")


def read_positions(path, tag):
    lines = open(path).read().splitlines()
    if tag == "final":
        idx = [i for i, l in enumerate(lines) if "Begin final coordinates" in l]
        if not idx:
            return None
        lines = lines[idx[-1]:]
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().upper().startswith("ATOMIC_POSITIONS"):
            start = i + 1
            break
    if start is None:
        return None
    out = []
    for ln in lines[start:]:
        p = ln.split()
        if len(p) == 4 and p[0] in ("Ta", "Se"):
            out.append((p[0], float(p[1]), float(p[2]), float(p[3])))
        elif out:
            break
    return out or None


def ta_nn(pos, cell):
    """Nearest-neighbour distance list for every Ta, minimum image in-plane."""
    ta = [(x, y, z) for s, x, y, z in pos if s == "Ta"]
    a1, a2 = cell[0], cell[1]
    out = []
    for i, p in enumerate(ta):
        ds = []
        for j, q in enumerate(ta):
            if i == j:
                continue
            best = None
            for s1 in (-1, 0, 1):
                for s2 in (-1, 0, 1):
                    dx = q[0] - p[0] + s1*a1[0] + s2*a2[0]
                    dy = q[1] - p[1] + s1*a1[1] + s2*a2[1]
                    dz = q[2] - p[2]
                    d = math.sqrt(dx*dx + dy*dy + dz*dz)
                    if best is None or d < best:
                        best = d
            ds.append(best)
        ds.sort()
        out.append(ds[:6])            # six nearest
    return out


def report(name, pos, cell):
    nn = ta_nn(pos, cell)
    flat = sorted(d for row in nn for d in row)
    lo, hi = flat[0], flat[-1]
    mean = sum(flat)/len(flat)
    var = sum((d-mean)**2 for d in flat)/len(flat)
    print(f"\n--- {name} ---")
    print(f"  Ta-Ta nearest-neighbour distances over all 13 Ta "
          f"({len(flat)} bonds)")
    print(f"    min {lo:.4f}   max {hi:.4f}   mean {mean:.4f}   "
          f"spread {hi-lo:.4f}   rms {math.sqrt(var):.4f} A")
    # coarse histogram
    nb = 12
    if hi - lo > 1e-6:
        counts = [0]*nb
        for d in flat:
            counts[min(nb-1, int((d-lo)/(hi-lo)*nb))] += 1
        for b, c in enumerate(counts):
            if c:
                print(f"    {lo+(b+0.5)*(hi-lo)/nb:6.3f} A  "
                      f"{'#'*c} ({c})")
    return lo, hi, mean, math.sqrt(var)


def main():
    run = os.environ.get("WORK", ".")
    ri = os.path.join(run, "sd_relax.in")
    ro = os.path.join(run, "sd_relax.out")
    cell = read_cell(ri)
    seed = read_positions(ri, "first")
    final = read_positions(ro, "final")

    print("=" * 64)
    print("STAR OF DAVID FORMATION CHECK")
    print("=" * 64)
    print(f"ideal 1T: every Ta has 6 neighbours at exactly {A_IDEAL:.4f} A "
          "(spread 0)")
    s = report("seeded input (what we started from)", seed, cell)
    if final is None:
        print("\n*** relaxation has not written final coordinates yet ***")
        return
    f = report("relaxed (what PBE gave back)", final, cell)

    print("\n" + "=" * 64)
    print("VERDICT")
    print("=" * 64)
    print(f"  shortest Ta-Ta : seed {s[0]:.4f} -> relaxed {f[0]:.4f} A  "
          f"({f[0]-s[0]:+.4f})")
    print(f"  NN spread      : seed {s[1]-s[0]:.4f} -> relaxed "
          f"{f[1]-f[0]:.4f} A  ({(f[1]-f[0])-(s[1]-s[0]):+.4f})")
    grew = (f[1]-f[0]) > (s[1]-s[0]) + 1e-3
    shrank = f[0] < s[0] - 1e-3
    if grew and shrank:
        print("\n  STAR FORMED: bonds contracted further than the seed and the")
        print("  distance distribution spread out. PBE supports the CDW.")
    elif (f[1]-f[0]) < 0.02:
        print("\n  STAR DID NOT FORM: relaxation flattened back toward uniform")
        print("  1T. The distortion is not stable here -- revisit.")
    else:
        print("\n  PARTIAL / AMBIGUOUS: distortion survives but did not deepen")
        print("  beyond the seed. Check the energy against sd_ideal before")
        print("  concluding anything.")


if __name__ == "__main__":
    main()
