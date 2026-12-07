"""Plotting conventions for the main-text figures (APS two-column layout).

    from style import APS_SC, APS_W, panel_label, save_figure, set_style, show_image

Sizes are in inches and points. Images follow one display convention:
QPI and LDOS maps in mako, Fermi surfaces in inferno, ``origin="lower"``, the
array's first axis (q_x or k_x) horizontal, extent [-1, 1]^2, bicubic
interpolation and a percentile colour window.
"""

from pathlib import Path

import numpy as np

# The widths of the paper's class (revtex4-2 reprint): \textwidth = 510 pt and \columnwidth = 246 pt,
# in TeX points (72.27 per inch). A figure exactly this wide, included at width=\textwidth or \linewidth,
# prints at the font sizes below. Until 1 Dec 2026 the figures were drawn at 6.75 and 3.375 in, which
# LaTeX enlarged, fonts included, by 4.5 % and 0.9 %; figures cropped to their content are kept at the
# full width by save_figure(..., width=...).
TEXT_W = 510 / 72.27    # 7.057 in
COLUMN_W = 246 / 72.27  # 3.404 in
APS_W = TEXT_W          # two-column figure width
APS_SC = COLUMN_W       # single-column figure width
FS_TICK = 8
FS_LEGEND = 7
FS_LABEL = 9
FS_PANEL = 10           # panel labels and panel titles
TICK_MAJOR = 3.5
TICK_MINOR = 2.0
TICK_PAD = 2
AXIS_LW = 0.9
GUIDE_LW = 0.75         # reference lines, arrows, outlines
PANEL_PAD = 8

# Muted categorical colours (denim, terracotta, forest green) and a subdued gold
# for a highlighted series; the warm ones tie in with the inferno Fermi surfaces.
SERIES_COLORS = ("#2F6FAE", "#D86432", "#33945D")
SELECTED_COLOR = "#E1B93F"
NEUTRAL_COLOR = "#8C8C8C"    # reference data, baselines, training points
MASK_COLOR = "#3A3A3A"       # masked q pixels (CDW and Bragg discs, outside the band window)
FERMI_CMAP = "inferno"       # Fermi surfaces, and every other image in k space

# mako for QPI and LDOS maps, so that they read apart from the Fermi surfaces: the 256
# colours of seaborn's mako (seaborn 0.12, BSD-3-Clause) as 8-bit RGB, from dark to light.
_MAKO_HEX = (
    "0b04050d04060e05080f060910060a11070c12080d13090f140910150a12160b13170c15180d16190e181a0e191b0f1a"
    "1c101c1d111d1e111f1f122020132221142322142523152624162825172926172b27182d28192e291930291a312a1b33"
    "2b1c352c1c362d1d382e1e392e1e3b2f1f3d30203e31214031214232224333234534244734254835254a35264c36274d"
    "37284f372851382953382a54392b563a2c583a2c593b2d5b3b2e5d3b2f5f3c30603c31623d31643d32663e33673e3469"
    "3e356b3f366d3f366f3f3770403872403974403a76403b78403c79413d7b413e7d413e7f413f80414082414184414285"
    "41438741448840468a40478b40488d40498e3f4a8f3f4b903f4c923e4d933e4f943e50953d51953d52963c53973c5598"
    "3b56983b57993b589a3a599a3a5b9b3a5c9b395d9c395e9c385f9c38619d38629d38639d37649e37659e37669e37689f"
    "36699f366a9f366b9f366ca0366da0366fa03670a03671a03572a13573a13574a13575a13576a23578a23579a2357aa2"
    "357ba3357ca3357da3357ea4347fa43480a43482a43483a53484a53485a53486a53487a63488a63489a6348ba6348ca7"
    "348da7348ea7348fa73490a83491a83492a83493a83495a93496a93497a93498a93499aa349aaa359baa359caa359eaa"
    "359fab35a0ab35a1ab36a2ab36a3ab36a4ab37a5ac37a6ac37a8ac38a9ac38aaac39abac39acac3aadac3aaead3bafad"
    "3cb1ad3cb2ad3db3ad3eb4ad3fb5ad3fb6ad40b7ad41b8ad42b9ad43baad44bcad45bdad46bead47bfad48c0ad49c1ad"
    "4bc2ad4cc3ad4dc4ad4fc5ad50c6ad52c7ad53c9ad55caad57cbad59ccad5bcdad5ecdad60ceac62cfac65d0ad68d1ad"
    "6ad2ad6dd3ad70d4ad73d4ad76d5ae79d6ae7cd6af7fd7af82d8b085d9b188d9b18bdab28edbb391dbb494dcb596ddb5"
    "99ddb69cdeb79edfb8a1dfb9a4e0bba6e1bca9e1bdabe2beaee3c0b0e4c1b2e4c2b5e5c4b7e6c5b9e6c7bbe7c8bee8ca"
    "c0e9ccc2e9cdc4eacfc6ebd1c8ecd2caedd4ccedd6ceeed7d0efd9d2f0dbd4f1dcd6f1ded8f2e0daf3e1dcf4e3def5e5"
)


def _mako():
    from matplotlib.colors import ListedColormap
    rgb = np.frombuffer(bytes.fromhex("".join(_MAKO_HEX)), dtype=np.uint8).reshape(-1, 3)
    return ListedColormap(rgb / 255.0, name="mako")


QPI_CMAP = _mako()

# Default colour windows: the high QPI floor lifts the scattering peaks off the
# broad pedestal; the Fermi surfaces are shown on their log scale.
QPI_PERCENTILES = (40.0, 99.5)
FERMI_PERCENTILES = (50.0, 99.5)


def set_style():
    """STIX fonts and the sizes above as matplotlib defaults; returns pyplot."""
    import matplotlib
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_PANEL,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
        "axes.linewidth": AXIS_LW, "axes.titlepad": PANEL_PAD, "axes.labelpad": TICK_PAD,
        "xtick.major.size": TICK_MAJOR, "ytick.major.size": TICK_MAJOR,
        "xtick.minor.size": TICK_MINOR, "ytick.minor.size": TICK_MINOR,
        "xtick.major.width": AXIS_LW, "ytick.major.width": AXIS_LW,
        "xtick.minor.width": AXIS_LW, "ytick.minor.width": AXIS_LW,
        "xtick.major.pad": TICK_PAD, "ytick.major.pad": TICK_PAD,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES_COLORS),
        "savefig.dpi": 300, "pdf.fonttype": 42,
    })
    return plt


def panel_label(ax, label):
    """Bold ``a)``-style label just outside the top-left corner of an axis."""
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FS_PANEL, fontweight="bold", clip_on=False)


def show_image(ax, image, percentiles=QPI_PERCENTILES, smoothing=0.0, mask=None, cmap=QPI_CMAP, **kwargs):
    """Draw a QPI map or Fermi surface in the display convention above: the defaults are those
    of a QPI map, and a Fermi surface passes its own percentiles and ``cmap=FERMI_CMAP``.
    ``smoothing`` is a Gaussian width in pixels, for display only. With ``mask``, the
    colour window comes from the mask pixels and the others are set to its lower end (cover
    them with ``mask_patch``)."""
    image = np.asarray(image, dtype=float)
    if smoothing > 0:
        from scipy.ndimage import gaussian_filter
        image = gaussian_filter(image, smoothing, mode="nearest")
    low, high = np.percentile(image if mask is None else image[mask], percentiles)
    if mask is not None:
        image = np.where(mask, image, low)
    options = dict(cmap=cmap, origin="lower", extent=(-1.0, 1.0, -1.0, 1.0),
                   vmin=low, vmax=high, interpolation="bicubic")
    return ax.imshow(image.T, **{**options, **kwargs})


def mask_patch(ax, window, discs, radius, scale):
    """Cover masked q in MASK_COLOR: outside the annulus ``window`` = (inner, outer) and inside
    discs of ``radius`` around the points ``discs``, all in the units of ``scale`` (the q of the
    outermost pixel centre, which show_image puts at 1 - 1/n of the axis; n = 64 here)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath
    k = (1.0 - 1.0 / 64) / scale
    theta = np.linspace(0.0, 2.0 * np.pi, 97)

    def circle(x, y, r, clockwise=False):
        t = theta[::-1] if clockwise else theta
        return np.column_stack([x + k * r * np.cos(t), y + k * r * np.sin(t)])

    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype=float)
    rings = [square, circle(0, 0, window[1], True), circle(0, 0, window[0])]
    rings += [circle(k * x, k * y, radius) for x, y in discs
              if window[0] < np.hypot(x, y) < window[1] + radius]
    vertices = np.concatenate(rings)
    codes = np.concatenate([[MplPath.MOVETO] + [MplPath.LINETO] * (len(r) - 2) + [MplPath.CLOSEPOLY] for r in rings])
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=MASK_COLOR, edgecolor="none", zorder=2.4))  # below the spines


def show_split(ax, left, right, percentiles=QPI_PERCENTILES, mask=None, seam=(0.0, 1.0)):
    """Two maps of the same q window in one square: ``left`` for q_x < 0, ``right`` for q_x > 0,
    each in its own percentile window (over ``mask`` pixels if given), with a white seam over
    the axes fraction ``seam`` of the height.
    Lossless for maps with inversion symmetry."""
    halves = []
    for image in (left, right):
        image = np.asarray(image, dtype=float)
        kept = image[mask] if mask is not None else image
        low, high = np.percentile(kept, percentiles)
        halves.append(np.clip((image - low) / (high - low), 0.0, 1.0))
    n = halves[0].shape[0]
    split = np.concatenate([halves[0][: n // 2], halves[1][n // 2:]], axis=0)
    show_image(ax, split, (0.0, 100.0), mask=mask, vmin=0.0, vmax=1.0)
    ax.axvline(0.0, *seam, color="white", lw=GUIDE_LW * 0.8, zorder=4)


def save_figure(fig, stem, formats=("pdf", "png"), dpi=300, bbox_inches="tight", width=None, pad=0.02):
    """Save ``stem.<ext>`` for each format and return the paths. With ``width`` (inches, e.g. APS_W),
    the figure is cropped to its content with ``pad`` above and below, and widened equally on both
    sides to exactly ``width``, so that it prints at its font sizes when included at that width."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    if width is not None:
        from matplotlib.transforms import Bbox
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())          # inches
        extra = width - box.width
        if extra < 0:
            raise ValueError(f"{stem.name}: the content is {box.width:.3f} in wide, more than {width:.3f} in")
        bbox_inches = Bbox.from_extents(box.x0 - extra / 2, box.y0 - pad, box.x1 + extra / 2, box.y1 + pad)
    paths = []
    for extension in formats:
        path = stem.with_suffix("." + extension.lstrip("."))
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
        paths.append(path)
    return tuple(paths)
