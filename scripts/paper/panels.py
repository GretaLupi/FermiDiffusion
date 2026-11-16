"""Panel helpers shared by the main-text figure scripts (fig2_training.py, paper_figures.py)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from style import AXIS_LW, FS_LABEL, FS_PANEL, FS_TICK, GUIDE_LW, PANEL_PAD, TICK_MAJOR, TICK_MINOR, TICK_PAD


def format_empty_square_axis(
    ax: Axes,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title_fontsize: float = FS_PANEL,
) -> None:
    """Format one empty, square image axis using the reference parameters."""

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_box_aspect(1)
    ax.set_facecolor("white")

    if title is not None:
        ax.set_title(title, fontsize=title_fontsize, pad=PANEL_PAD)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=TICK_PAD)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=TICK_PAD)

    # The reference image has no visible numerical ticks.  The tick styling is
    # still set here so it is inherited if tick locations are supplied later.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(
        which="major",
        labelsize=FS_TICK,
        length=TICK_MAJOR,
        width=AXIS_LW,
        pad=TICK_PAD,
    )
    ax.tick_params(which="minor", length=TICK_MINOR, width=AXIS_LW)

    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LW)



def add_comparison_groups(
    fig: Figure,
    groups,
    *,
    column_title_size: float,
    group_titles: Tuple[str, str] | None,
    panel_wspace: float,
) -> Dict[str, Axes]:
    """Add the two labelled 2-by-2 QPI/Fermi-surface groups to ``groups``.

    ``groups`` is a one-row, two-column grid specification, so the same
    groups can fill a figure of their own or the top of a larger one.
    """

    axes: Dict[str, Axes] = {}
    for group_index, group_label in enumerate(("a", "b")):
        group_grid = groups[0, group_index].subgridspec(
            2,
            2,
            wspace=panel_wspace,
            hspace=0.30,
        )

        qpi_top = fig.add_subplot(group_grid[0, 0])
        fermi_top = fig.add_subplot(group_grid[0, 1])
        qpi_bottom = fig.add_subplot(group_grid[1, 0])
        fermi_bottom = fig.add_subplot(group_grid[1, 1])

        format_empty_square_axis(
            qpi_top,
            title="QPI",
            xlabel=r"$q_x$",
            ylabel=r"$q_y$",
            title_fontsize=column_title_size,
        )
        format_empty_square_axis(
            fermi_top,
            title="Fermi surface",
            xlabel=r"$k_x$",
            ylabel=r"$k_y$",
            title_fontsize=column_title_size,
        )
        format_empty_square_axis(
            qpi_bottom,
            xlabel=r"$q_x$",
            ylabel=r"$q_y$",
        )
        format_empty_square_axis(
            fermi_bottom,
            xlabel=r"$k_x$",
            ylabel=r"$k_y$",
        )

        if group_titles is None:
            qpi_top.text(
                -0.34,
                1.27,
                f"{group_label})",
                transform=qpi_top.transAxes,
                ha="left",
                va="bottom",
                fontsize=FS_PANEL,
                fontweight="bold",
                clip_on=False,
            )
        else:
            # Offset in points from the axis top, so the header clears the
            # column titles whatever the axis size.
            qpi_top.annotate(
                f"{group_label})  {group_titles[group_index]}",
                xy=(-0.34, 1.0),
                xycoords="axes fraction",
                xytext=(0.0, PANEL_PAD + 1.3 * column_title_size + 3.0),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=FS_PANEL,
                fontweight="bold",
                annotation_clip=False,
            )

        axes.update(
            {
                f"{group_label}_qpi_top": qpi_top,
                f"{group_label}_fermi_top": fermi_top,
                f"{group_label}_qpi_bottom": qpi_bottom,
                f"{group_label}_fermi_bottom": fermi_bottom,
            }
        )

    return axes



def select_benchmark_representatives(
    dataset_indices: np.ndarray,
    targets: np.ndarray,
    metrics: np.ndarray,
) -> list:
    """Three representative draws, by the rule of the benchmark's own figure.

    k-means (k = 3, seeded) over an SVD latent of the unique targets, then in
    each cluster the draw whose MaxMetric is nearest the median of the draws
    on its most central test items.  Returned in test-item order.
    """

    from scipy.cluster.vq import kmeans2

    ids = np.asarray(dataset_indices).astype(int)
    unique_ids, first = np.unique(ids, return_index=True)
    flat = np.asarray(targets)[first].reshape(len(first), -1).astype(np.float64)
    flat -= flat.mean(axis=1, keepdims=True)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12
    centred = flat - flat.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    n_latent = min(12, len(u) - 1)
    latent = u[:, :n_latent] * s[:n_latent]
    centroids, labels = kmeans2(latent, 3, minit="++", iter=100, seed=42)
    selected = []
    for cluster in range(3):
        members = np.flatnonzero(labels == cluster)
        distances = np.linalg.norm(latent[members] - centroids[cluster], axis=1)
        n_central = max(5, len(members) // 2)
        central = unique_ids[members[np.argsort(distances)[:n_central]]]
        candidates = np.flatnonzero(np.isin(ids, central))
        median = np.median(metrics[candidates])
        nearest = np.argmin(np.abs(metrics[candidates] - median))
        selected.append(int(candidates[nearest]))
    return sorted(selected, key=lambda position: int(ids[position]))



def format_performance_axis(ax: Axes, sigma: np.ndarray) -> None:
    """Apply the shared publication style to one MaxMetric grid axis."""

    positions = np.arange(len(sigma), dtype=float)
    ax.set_xlim(-0.42, len(sigma) - 0.58)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(positions, [f"{value:g}" for value in sigma])
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_xlabel(r"Sampling noise $\sigma$", fontsize=FS_LABEL, labelpad=TICK_PAD)
    ax.set_ylabel("MaxMetric", fontsize=FS_LABEL, labelpad=TICK_PAD)
    ax.tick_params(
        which="major",
        labelsize=FS_TICK,
        length=TICK_MAJOR,
        width=AXIS_LW,
        pad=TICK_PAD,
    )
    ax.tick_params(which="minor", length=TICK_MINOR, width=AXIS_LW)
    ax.grid(True, color="0.88", linewidth=GUIDE_LW * 0.65, alpha=0.65)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LW)
        spine.set_color("black")



def metric_panel(ax, sigma, values_per_sigma, color, label, rng, center=np.mean):
    """One series in the Fig. 3 style: every value as a pale jittered point, the mean
    (or ``center``) as a line, the 5-95 % envelope shaded; sigma categorical."""
    x = np.arange(len(sigma), dtype=float)
    for position, values in zip(x, values_per_sigma):
        ax.scatter(position + rng.uniform(-0.045, 0.045, len(values)), values, s=2.0, color=color, alpha=0.12,
                   linewidths=0.0, rasterized=True, zorder=1)
    ax.fill_between(x, [np.quantile(v, 0.05) for v in values_per_sigma],
                    [np.quantile(v, 0.95) for v in values_per_sigma], color=color, alpha=0.10, linewidth=0.0,
                    zorder=2)
    ax.plot(x, [center(v) for v in values_per_sigma], color=color, marker="o", markersize=2.3, linewidth=0.85,
            label=label, zorder=4)

