#!/usr/bin/env python3
"""Fig. 7 of the paper: the measured 1T-TaSe2 grid, panels (a)-(d), over the broadening study, panels (e)-(i).

    python scripts/paper/fig7_tase2.py [--out-dir results/tase2_chiral/broadening]
        -> figures/paper/fig7_tase2.{pdf,png}

(a)-(d) are figures/paper/figA_tase2_experiment.pdf as paper_figures.py makes it (--only figA_tase2_experiment),
placed as it is. (e)-(i) are drawn here, in the style of broadening_figure.py and with its load() and
curve_panels(): (e) the schematic of the monolayer on HOPG with its two self-energies, drawn by Jose
(assets/tase2_hopg_schematic.pdf, from his fig8_broadening.pdf of 3 Dec 2026), (f) the QPI of the second test map
of the broadening figure at five broadenings eta, (g)-(i) the curve panels of that figure. The panels and the layout
are those of the figure Jose stacked from two PDFs on 4 Dec 2026, which this script replaces so that Fig. 7 is made
from the repository like the others.

Needs the broadening inputs and draws, which are on Zenodo (unpack tase2_chiral_broadening_files_not_in_git.tar
in results/tase2_chiral/broadening/, as ff_shared_only.json lists them, or pass --out-dir), and pymupdf, which
stacks the PDFs as vectors (pip install -e ".[figures]").
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

# pymupdf imports the standard library's statistics, which scripts/paper/statistics.py would shadow: import it
# with this folder (put first on sys.path when the script runs) out of the path
_path = sys.path[:]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
try:
    import pymupdf
except ImportError:
    pymupdf = None
finally:
    sys.path[:] = _path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(REPO / "src")]
import broadening_figure as bf  # noqa: E402
from style import APS_W, FS_LABEL, FS_LEGEND, FS_PANEL, save_figure, set_style, show_image  # noqa: E402

TOP = REPO / "figures" / "paper" / "figA_tase2_experiment.pdf"
SCHEMATIC = HERE / "assets" / "tase2_hopg_schematic.pdf"
OUTPUT = REPO / "figures" / "paper" / "fig7_tase2"

# lower half, in inches from its top edge: eta titles, maps, gap for the panel letters, curves, x labels
HEIGHT = 2.80
TITLES, MAPS, GAP, LABELS = 0.22, 0.95, 0.28, 0.36


def lower_half(plt, out_dir: Path, path: Path) -> tuple[float, float, float, float]:
    """Draw (e)-(i) with an empty slot for the schematic; return the slot (x0, y0, x1, y1) in points from the
    top-left corner of the lower half."""
    maps, test, draws, samples, summary = bf.load(out_dir)
    if summary is None:
        raise SystemExit(f"{out_dir}: needs broadening.json and the draws of every eta shown (Zenodo, ff_shared_only.json)")
    index = samples[1]                       # the map in the upper half of the band, as in Jose's figure
    fig = plt.figure(figsize=(APS_W, HEIGHT))
    row = fig.add_gridspec(1, len(bf.SHOWN) + 2, width_ratios=(1, 0.16) + (1,) * len(bf.SHOWN), left=0.03,
                           right=0.99, top=1 - TITLES / HEIGHT, bottom=1 - (TITLES + MAPS) / HEIGHT, wspace=0.06)
    first = None
    for c, eta in enumerate(bf.SHOWN, start=2):
        ax = fig.add_subplot(row[0, c])
        show_image(ax, maps[eta][index])
        bf.frame(ax)
        ax.set_title(rf"$\eta={eta:g}$ meV", fontsize=FS_LABEL, pad=3)
        if first is None:
            ax.set_ylabel("QPI", fontsize=FS_LEGEND)
            first = ax
    curves = fig.add_gridspec(1, 3, left=0.07, right=0.98, top=1 - (TITLES + MAPS + GAP) / HEIGHT,
                              bottom=LABELS / HEIGHT, wspace=0.42)
    bf.curve_panels(fig, curves, summary, letters=("g)", "h)", "i)"))

    fig.canvas.draw()
    box = first.get_position()                                    # after the equal aspect is applied
    label = first.yaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    top = 1 - 0.03 / HEIGHT
    fig.text(0.005, top, "e)", fontweight="bold", fontsize=FS_PANEL, va="top")
    fig.text(label.x0 - 0.004, top, "f)", fontweight="bold", fontsize=FS_PANEL, va="top", ha="right")
    width, height = APS_W * 72, HEIGHT * 72
    # from under the letter e) to a little below the maps, and up to the QPI label of (f); the schematic keeps its
    # proportions and is centred in it
    slot = (0.01 * width, (1 - top) * height + 4, label.x0 * width - 4, (1 - box.y0) * height + 8)
    save_figure(fig, path.with_suffix(""), formats=("pdf",), bbox_inches=None)
    plt.close(fig)
    return slot


def stack(lower: Path, slot, output: Path) -> None:
    """The top figure over the lower half, with the schematic in its slot, all as vectors."""
    if pymupdf is None:
        raise SystemExit('fig7_tase2.py needs pymupdf to stack the PDFs: pip install -e ".[figures]"')
    top, bottom, schematic = (pymupdf.open(p) for p in (TOP, lower, SCHEMATIC))
    t, b = top[0].rect, bottom[0].rect
    if abs(t.width - b.width) > 0.5:
        raise SystemExit(f"widths differ: {TOP.name} {t.width:.1f} pt, lower half {b.width:.1f} pt")
    out = pymupdf.open()
    page = out.new_page(width=t.width, height=t.height + b.height)
    page.show_pdf_page(t, top, 0)
    page.show_pdf_page(b + (0, t.height, 0, t.height), bottom, 0)
    x0, y0, x1, y1 = slot
    page.show_pdf_page(pymupdf.Rect(x0, t.height + y0, x1, t.height + y1), schematic, 0, keep_proportion=True)
    out.set_metadata({"title": "Fig. 7: measured 1T-TaSe2 and the loss of information by the self-energy",
                      "creator": "scripts/paper/fig7_tase2.py"})
    out.save(output.with_suffix(".pdf"), garbage=3, deflate=True)
    page.get_pixmap(dpi=300).save(output.with_suffix(".png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=REPO / "results" / "tase2_chiral" / "broadening")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plt = set_style()
    with tempfile.TemporaryDirectory() as tmp:
        lower = Path(tmp) / "fig7_lower.pdf"
        slot = lower_half(plt, args.out_dir, lower)
        stack(lower, slot, args.output)
    print(args.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
