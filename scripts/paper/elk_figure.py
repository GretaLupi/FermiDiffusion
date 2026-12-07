"""Appendix figure of the NbSe2 tip model: the Fermi surface of monolayer 1H-NbSe2 that the tip sees, from
Jose's Elk calculation (fig:app_nbse2_tunnelling).

    python scripts/paper/elk_figure.py extract <figA_nbse2_tunnelling.pdf>   # once, from Jose's figure
    python scripts/paper/elk_figure.py                                      # -> figures/appendix/figA_nbse2_tunnelling.pdf

The layout is Jose's, in the fonts and colours of style.py. (a) The planar junction of the calculation, his 3D
render (assets/nbse2_junction.png) embedded at its own resolution, with his labels. (b) The momentum-resolved
spectral function A(k, E_F) and (c) the momentum-resolved transmission W(k, E_F), both on |k_x|, |k_y| <=
0.6 |G| as the NbSe2 Fermi surfaces of the benchmark, each normalized to its maximum and shown on a linear
scale from 0 to that maximum, with a colorbar from 0 to max below.

The two maps come from the image of Jose's figure (Overleaf, 30 Nov 2026): ``extract`` maps the 628 x 628
rasters embedded in the PDF back through matplotlib's magma, which loses nothing beyond the 8-bit colour depth
(dft/nbse2_elk/maps_from_figure.json gives the residuals), and turns them by 90 degrees into the frame of our
NbSe2 images, b1 along +k_x (fermidiffusion.nbse2.dataset.ORIENTATION_DEG), where the K pockets sit at the top
and bottom. The Elk calculation itself, with its archived export, notebook and a script that draws A(k, E_F) and
W(k, E_F) straight from the export (fig_tunnelling_fs.py, needs elkpy's parser), is in
dft/nbse2_tunnelling_fermi_surface/.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from common import FIGURES, REPO
from style import (APS_SC, FERMI_CMAP, FS_LABEL, FS_PANEL, FS_TICK, GUIDE_LW, SERIES_COLORS, TICK_MAJOR,
                   panel_label, save_figure, set_style, show_image)

MAPS = REPO / "dft" / "nbse2_elk" / "maps_from_figure.npz"
JUNCTION = Path(__file__).resolve().parent / "assets" / "nbse2_junction.png"
SOURCE_COLORMAP = "magma"


def extract(pdf: Path) -> None:
    """The junction render and the two maps of Jose's figure PDF -> assets/ and dft/nbse2_elk/."""
    import matplotlib
    import matplotlib.pyplot as plt

    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["pdfimages", "-png", str(pdf), f"{folder}/img"], check=True)
        images = {p.name: plt.imread(p) for p in sorted(Path(folder).glob("img-*.png"))}
    render, alpha = images["img-000.png"], images["img-001.png"]
    shapes = {"render": render.shape, "A": images["img-002.png"].shape, "W": images["img-004.png"].shape}
    if shapes != {"render": (548, 872, 3), "A": (628, 628, 3), "W": (628, 628, 3)}:
        raise ValueError(f"not the expected figure: {shapes}")
    plt.imsave(JUNCTION, np.dstack([render, alpha]))

    lut = np.round(matplotlib.colormaps[SOURCE_COLORMAP](np.linspace(0.0, 1.0, 256))[:, :3] * 255)
    maps, residuals = {}, {}
    for key, name in (("A", "img-002.png"), ("W", "img-004.png")):
        rgb = np.round(images[name][..., :3] * 255)
        distance = ((rgb[..., None, :] - lut) ** 2).sum(-1)
        level = distance.argmin(-1)
        residual = np.sqrt(np.take_along_axis(distance, level[..., None], -1)[..., 0])
        residuals[key] = {"median": float(np.median(residual)), "max": float(residual.max())}
        # raster rows run top-down: flip to origin lower and put k_x first, then turn into our frame
        maps[key] = np.rot90(level[::-1].T).astype(np.uint8)

    MAPS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MAPS, A=maps["A"], W=maps["W"])
    commit = subprocess.run(["git", "-C", str(pdf.parent), "log", "-1", "--format=%h %ad %an", "--date=short", "--",
                             pdf.name], capture_output=True, text=True).stdout.strip() or None
    record = {
        "what": "A(k, E_F) and W(k, E_F) of monolayer 1H-NbSe2 from Jose's Elk calculation, recovered from the image "
                "of his figure until the Elk output is in dft/",
        "source_pdf": pdf.name, "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "source_commit": commit,
        "method": f"embedded 628 x 628 rasters mapped back through matplotlib's {SOURCE_COLORMAP} (nearest of 256 "
                  "entries), stored as 8-bit levels (value = level / 255, each map normalized to its maximum)",
        "frame": "first array axis k_x, origin lower, b1 along +k_x as in fermidiffusion.nbse2.dataset; turned by 90 "
                 "degrees from the figure",
        "window": "|k_x|, |k_y| <= 0.6 |G|",
        "residual_rgb_255": residuals,
    }
    MAPS.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(residuals))


def draw() -> Path:
    plt = set_style()
    with np.load(MAPS) as data:
        maps = {key: data[key] / 255.0 for key in ("A", "W")}
    render = plt.imread(JUNCTION)

    # Layout in inches, as in Jose's figure: the render centred above two maps, each with its colorbar
    # below. The sizes make the cropped figure COLUMN_W wide, so it prints at its font sizes.
    width, height = APS_SC, 3.62
    side, gap, bar, bar_gap = 1.415, 0.19, 0.085, 0.10
    left = 0.13 * side + 0.035
    bar_y = 0.33
    map_y = bar_y + bar + bar_gap
    render_w = 2.18
    render_h = render_w * render.shape[0] / render.shape[1]
    render_x = left + side + gap / 2 - render_w / 2
    render_y = map_y + side + 0.25

    fig = plt.figure(figsize=(width, height))

    def axes_at(x, y, w, h):
        return fig.add_axes((x / width, y / height, w / width, h / height))

    # interpolation "none" embeds the pixels of the render and of the maps as they are, so the PDF
    # viewer scales them; resampling at a fixed dpi breaks up the thin edges of the render
    ax_a = axes_at(render_x, render_y, render_w, render_h)
    ax_a.imshow(render, interpolation="none")
    ax_a.set_axis_off()
    # Jose's labels, at his positions on the render (fractions of its width and height from the top left)
    for x, y, text, color in ((0.021, 0.176, "tip plane", SERIES_COLORS[0]),
                              (-0.014, 0.675, r"1H-NbSe$_2$", "black"),
                              (0.023, 0.825, "exit plane", SERIES_COLORS[1])):
        ax_a.text(x, 1.0 - y, text, transform=ax_a.transAxes, ha="left", va="center", fontsize=FS_LABEL,
                  color=color, clip_on=False)

    for j, (key, name, label) in enumerate((("A", r"$A(\mathbf{k},E_F)$", "b)"),
                                            ("W", r"$W(\mathbf{k},E_F)$", "c)"))):
        x = left + j * (side + gap)
        ax = axes_at(x, map_y, side, side)
        image = show_image(ax, maps[key], (0.0, 100.0), cmap=FERMI_CMAP, vmin=0.0, vmax=1.0,
                           interpolation="none")
        ax.set_axis_off()
        panel_label(ax, label)
        cax = axes_at(x, bar_y, side, bar)
        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=(0.0, 1.0))
        # 0 and max flush with the ends of the bar, so that nothing sticks out of the column
        for tick, text, align in zip(colorbar.ax.set_xticklabels(("0", "max")), ("0", "max"), ("left", "right")):
            tick.set_horizontalalignment(align)
        colorbar.ax.tick_params(labelsize=FS_TICK, length=TICK_MAJOR * 0.7)
        colorbar.outline.set_linewidth(GUIDE_LW)
        colorbar.set_label(name + " (arb. units)", fontsize=FS_LABEL, labelpad=1.0)

    # a) in the column of b), level with the top of the render
    fig.text((left - 0.13 * side) / width, (render_y + render_h) / height, "a)", ha="left", va="top",
             fontsize=FS_PANEL, fontweight="bold")
    return save_figure(fig, FIGURES / "figA_nbse2_tunnelling", formats=("pdf",))[0]


if __name__ == "__main__":
    if sys.argv[1:2] == ["extract"]:
        extract(Path(sys.argv[2]).resolve())
    else:
        print(draw())
