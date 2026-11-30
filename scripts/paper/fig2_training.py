"""Main-text Fig. 2, training data and network, from this repo's run records.

    python scripts/paper/fig2_training.py [--output figures/paper]
        -> fig2_training.svg, and .pdf and .png when Inkscape is found

(a) Square lattice: test samples 362 and 367 of results/square_mirrored, a mirror pair
(t', t'', E) = (0.48, -0.55, 1.66) and (-0.48, 0.55, -1.66). Their QPI maps correlate at
r = 0.99 while the Fermi surfaces differ by a shift of (pi, pi), so that each map has two
valid Fermi surfaces. (b) 1H-NbSe2: training maps 469 and 148 of results/nbse2_tip, the
Hamiltonians and energies of the earlier panel (band quantiles 0.63 and 0.11; 104 meV above
and 182 meV below half filling), seen through the tip at 3.9 and 1.8 A, with the pixels
masked in the model input in grey. Until 2026-11-30 the panels showed results/square_lattice
(test samples 11 and 1) and results/nbse2 without the tip (training samples 234 and 74).
Fermi surfaces on the log scale the network sees; square-lattice display smoothing as in
the earlier Fig. 2.

(c) The U-Net schematic, drawn by hand in Inkscape (assets/fig2c_unet.svg), with text
converted to paths (Inkscape 1.4), ids prefixed "fig2c-" and stroke joins and caps written
out, so that matplotlib's stylesheet does not change them. Its images are part of the
drawing, not of a run record.

matplotlib draws (a, b) and the (c) header into an SVG with room left for the schematic,
which is nested into it. Inkscape turns the SVG into PDF and PNG (set INKSCAPE if it is not
on PATH). Reads stored results only.
"""

import argparse
import io
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from common import REPO, split, targets
from panels import add_comparison_groups
from paper_figures import nbse2_mask
from style import APS_SC, FERMI_CMAP, FERMI_PERCENTILES, FS_LABEL, FS_PANEL, QPI_PERCENTILES, set_style, show_image

from fermidiffusion.nbse2.experiment import masks

ASSET = Path(__file__).resolve().parent / "assets" / "fig2c_unet.svg"
STEM = "fig2_training"
# system, split, samples (top, bottom), title, QPI colour window, QPI display smoothing (px)
PAIRS = (("square_mirrored", "test", (362, 367), "Square lattice", QPI_PERCENTILES, 1.0),
         ("nbse2_tip", "train", (469, 148), r"1H-NbSe$_2$", QPI_PERCENTILES, 0.0))
TOP = APS_SC * 0.64      # inches: (a, b) with their headers, as in the earlier Fig. 2
HEADER = 0.30            # inches: the (c) header row
BOTTOM = 0.04            # inches below the schematic
SVG_NS, XLINK_NS = "http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"
MM = 1.0 / 25.4          # inches per mm


def asset_size() -> tuple[float, float]:
    """Width and height of the schematic in inches (its width/height attributes are in mm)."""
    root = ET.parse(ASSET).getroot()
    return tuple(float(root.get(key).removesuffix("mm")) * MM for key in ("width", "height"))


def draw(plt):
    """(a, b) and the (c) header, with room left for the schematic; returns the figure and
    the schematic's box (x, y from the top-left corner, width, height) in inches."""
    width, height = asset_size()
    total = TOP + HEADER + height + BOTTOM
    fig = plt.figure(figsize=(APS_SC, total))
    groups = fig.add_gridspec(1, 2, left=0.09, right=0.95, top=1.0 - 0.21 * TOP / total,
                              bottom=1.0 - 0.90 * TOP / total, wspace=0.14)
    axes = add_comparison_groups(fig, groups, column_title_size=FS_LABEL,
                                  group_titles=tuple(p[3] for p in PAIRS), panel_wspace=0.45)
    for letter, (system, name, rows, _, qpi_window, smoothing) in zip("ab", PAIRS):
        data = split(system, name)
        fermi = targets(data["fermi"][list(rows)])
        mask = masks()[1] if system.startswith("nbse2") else None
        for row, index, target in zip(("top", "bottom"), rows, fermi):
            show_image(axes[f"{letter}_qpi_{row}"], data["qpi"][index], qpi_window, smoothing, mask=mask)
            if mask is not None:
                nbse2_mask(axes[f"{letter}_qpi_{row}"])
            show_image(axes[f"{letter}_fermi_{row}"], target, FERMI_PERCENTILES, cmap=FERMI_CMAP)
    # the (c) header starts where the (a) header does
    anchor = axes["a_qpi_top"]
    anchor.apply_aspect()
    position = anchor.get_position()
    fig.text(position.x0 - 0.34 * position.width, 1.0 - (TOP + 0.5 * HEADER) / total,
             "c)  Cross-attention conditional U-Net", ha="left", va="center", fontsize=FS_PANEL,
             fontweight="bold")
    return fig, ((APS_SC - width) / 2, TOP + HEADER, width, height)


def compose(fig, box, path: Path) -> None:
    """Save the figure as SVG with the schematic nested into ``box`` (inches)."""
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", dpi=300, bbox_inches=None)
    host = ET.fromstring(buffer.getvalue())
    asset = ET.parse(ASSET).getroot()
    x, y, width, height = (72.0 * v for v in box)    # matplotlib's SVG user unit is the point
    nested = ET.SubElement(host, f"{{{SVG_NS}}}svg", {
        "x": f"{x:.3f}", "y": f"{y:.3f}", "width": f"{width:.3f}", "height": f"{height:.3f}",
        "viewBox": asset.get("viewBox"), "overflow": "visible"})
    nested.extend(list(asset))
    ET.ElementTree(host).write(path, xml_declaration=True, encoding="utf-8")


def inkscape() -> str | None:
    found = os.environ.get("INKSCAPE") or shutil.which("inkscape")
    for candidate in (r"C:\Program Files\Inkscape\bin\inkscape.com", r"C:\Program Files\Inkscape\bin\inkscape.exe"):
        if not found and Path(candidate).exists():
            found = candidate
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "figures" / "paper")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt = set_style()
    fig, box = draw(plt)
    svg = args.output / f"{STEM}.svg"
    compose(fig, box, svg)
    plt.close(fig)
    written = [svg]
    executable = inkscape()
    if executable is None:
        print("Inkscape not found (set INKSCAPE): wrote the SVG only")
    else:
        for extension, options in (("pdf", []), ("png", ["--export-dpi=300", "--export-background=white",
                                                        "--export-background-opacity=1"])):
            target = svg.with_suffix("." + extension)
            subprocess.run([executable, str(svg), f"--export-type={extension}", f"--export-filename={target}",
                            *options], check=True, capture_output=True)
            written.append(target)
    print("\n".join(str(p) for p in written))


if __name__ == "__main__":
    main()
