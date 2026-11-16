"""Plotting conventions for the main-text figures (APS two-column layout).

    from style import APS_SC, APS_W, panel_label, save_figure, set_style, show_image

Sizes are in inches and points. Images follow one display convention:
inferno, ``origin="lower"``, the array's first axis (q_x or k_x) horizontal,
extent [-1, 1]^2, bicubic interpolation and a percentile colour window.
"""

from pathlib import Path

import numpy as np

APS_W = 6.75            # two-column figure width
APS_SC = 3.375          # single-column figure width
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
# for a highlighted series; the warm ones tie in with the inferno images.
SERIES_COLORS = ("#2F6FAE", "#D86432", "#33945D")
SELECTED_COLOR = "#E1B93F"
NEUTRAL_COLOR = "#8C8C8C"    # reference data, baselines, training points
MASK_COLOR = "#3A3A3A"       # masked q pixels (CDW and Bragg discs, outside the band window)
IMAGE_CMAP = "inferno"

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


def show_image(ax, image, percentiles=QPI_PERCENTILES, smoothing=0.0, mask=None, **kwargs):
    """Draw a QPI map or Fermi surface in the display convention above.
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
    options = dict(cmap=IMAGE_CMAP, origin="lower", extent=(-1.0, 1.0, -1.0, 1.0),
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


def save_figure(fig, stem, formats=("pdf", "png"), dpi=300, bbox_inches="tight"):
    """Save ``stem.<ext>`` for each format and return the paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in formats:
        path = stem.with_suffix("." + extension.lstrip("."))
        fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
        paths.append(path)
    return tuple(paths)
