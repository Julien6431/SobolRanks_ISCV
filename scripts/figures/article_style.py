"""Shared drawing helpers for the article figures.

Boxplots with jittered points (``render``), horizontal header legends, layout
assertions and tightly cropped PDF export. Cropping measures the rendered ink
with Ghostscript (``rungs``), so it must be available on the ``PATH``.
"""

import hashlib
import re
import subprocess
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[2]
FONT_SCALE = 4 / 3

COLORS = {
    "iscv_ranks": "#2878B5",
    "meaiscv_ranks": "#9463B5",
    "ranks": "#29978C",
    "pick_freeze": "#D88030",
    "iscv_knn": "#2878B5",
    "mc_knn": "#29978C",
    "mc": "#D88030",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_legend_alignment(ax):
    """Check that legend text and the horizontal y label share a baseline."""
    renderer = ax.figure.canvas.get_renderer()
    legend = ax.get_legend()
    label = ax.yaxis.label
    text = legend.get_texts()[0]
    label_baseline = label.get_transform().transform(label.get_position())[1]
    legend_baseline = text.get_transform().transform(text.get_position())[1]
    assert label.get_verticalalignment() == text.get_verticalalignment() == "baseline"
    assert abs(label_baseline - legend_baseline) < 0.5
    label_bounds = label.get_window_extent(renderer)
    legend_bounds = legend.get_window_extent(renderer)
    assert legend_bounds.x0 > label_bounds.x1 + 8
    for bounds in (label_bounds, legend_bounds):
        assert bounds.y0 > ax.get_window_extent(renderer).y1
        assert ax.figure.bbox.contains(bounds.x0, bounds.y0)
        assert ax.figure.bbox.contains(bounds.x1, bounds.y1)


def add_aligned_legend(ax, handles, labels=None, *, font_scale=1.0):
    """Put the shared legend to the right of the y label on the same row."""
    header_y = ax.yaxis.label.get_position()[1]
    legend = ax.legend(
        handles=handles, **({"labels": labels} if labels is not None else {}),
        loc="center right", bbox_to_anchor=(1, header_y),
        ncols=len(handles), frameon=False, fontsize=12 * font_scale, borderaxespad=0,
        borderpad=0, handlelength=2.1, columnspacing=1.6,
    )
    ax.figure.canvas.draw()
    # Keep the entire header on one row when larger text needs more width.
    for _ in range(3):
        renderer = ax.figure.canvas.get_renderer()
        label_bounds = ax.yaxis.label.get_window_extent(renderer)
        legend_bounds = legend.get_window_extent(renderer)
        overlap = label_bounds.x1 + 16 - legend_bounds.x0
        if overlap <= 0:
            break
        width, height = ax.figure.get_size_inches()
        extra_width = (overlap + 12) / (ax.figure.dpi * ax.get_position().width)
        ax.figure.set_size_inches(width + extra_width, height)
        ax.figure.canvas.draw()
    label = ax.yaxis.label
    text = legend.get_texts()[0]
    label_baseline = label.get_transform().transform(label.get_position())[1]
    legend_baseline = text.get_transform().transform(text.get_position())[1]
    header_y += (label_baseline - legend_baseline) / ax.get_window_extent().height
    legend.set_bbox_to_anchor((1, header_y), transform=ax.transAxes)
    ax.figure.canvas.draw()
    verify_legend_alignment(ax)
    return legend


def render(data, methods, template, *, ax=None, show_legend=True,
           ylabel_suffix="", xlabels=None, ylabel=None, font_scale=1.0):
    keys = [key for key in COLORS if key in data and key in methods]
    if not keys:
        raise ValueError("No supported estimator data")
    dimensions = data[keys[0]].shape[1]
    if xlabels is None:
        xlabels = [template.format(i=i) for i in range(1, dimensions + 1)]
    elif len(xlabels) != dimensions:
        raise ValueError("Expected one x-axis label per data column")
    positions = np.arange(1, dimensions + 1)
    n_methods = len(keys)
    group_width = 0.64
    width = min(0.23, group_width / n_methods * 0.85)
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * group_width / n_methods
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(12.8, dimensions * 1.35), 6.3))
        fig.subplots_adjust(left=0.085, right=0.98, bottom=0.10, top=0.90)
    else:
        fig = ax.figure
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E6EBF0", linewidth=0.8)
    rng = np.random.default_rng(42)
    handles, samples, point_count = [], [], 0

    for key, offset in zip(keys, offsets):
        values = data[key]
        if values.ndim != 2 or values.shape[1] != dimensions or not np.isfinite(values).all():
            raise ValueError(f"Invalid prediction array: {key}")
        color = COLORS[key]
        centers = positions + offset
        samples.append(values.ravel())
        ax.boxplot(
            values, positions=centers, widths=width, patch_artist=True,
            showfliers=False, manage_ticks=False,
            boxprops={"facecolor": to_rgba(color, 0.20), "edgecolor": color,
                      "linewidth": 1.25, "zorder": 3},
            medianprops={"color": color, "linewidth": 2.0, "zorder": 5},
            whiskerprops={"color": color, "linewidth": 1.0, "zorder": 3},
            capprops={"color": color, "linewidth": 1.0, "zorder": 3},
        )
        for column, center in enumerate(centers):
            points = ax.scatter(
                center + rng.uniform(-width * 0.36, width * 0.36, values.shape[0]),
                values[:, column], s=12, color=color, alpha=0.36,
                edgecolors="none", zorder=2,
            )
            np.testing.assert_array_equal(points.get_offsets()[:, 1], values[:, column])
            point_count += values.shape[0]
        handles.append(Patch(
            facecolor=to_rgba(color, 0.20), edgecolor=color,
            label=methods[key]["label"], linewidth=1.25,
        ))

    if "ref_values" in data:
        reference = data["ref_values"]
        if reference.shape != (dimensions,) or not np.isfinite(reference).all():
            raise ValueError("Invalid reference array")
        samples.append(reference)
        lines = ax.hlines(
            reference, positions - 0.43, positions + 0.43,
            color="#404852", linewidth=1.5, linestyles=(0, (4, 3)), zorder=6,
        )
        np.testing.assert_array_equal(
            [segment[0, 1] for segment in lines.get_segments()], reference
        )
        handles.append(Line2D(
            [0], [0], color="#404852", linewidth=1.5,
            linestyle=(0, (4, 3)), label="Reference value",
        ))

    ax.set_xticks(positions, xlabels)
    ax.set_xlim(0.4, dimensions + 0.6)
    all_values = np.concatenate(samples)
    spread = np.ptp(all_values)
    margin = spread * 0.09 if spread else max(abs(all_values[0]) * 0.09, 0.01)
    ax.set_ylim(all_values.min() - margin, all_values.max() + margin)
    if ylabel is None:
        if "Sh" in template:
            ylabel = "Shapley effect"
        elif "^T" in template:
            ylabel = "Total-order Sobol index"
        else:
            ylabel = "First-order Sobol index"
    ax.set_ylabel(ylabel + ylabel_suffix, rotation=0, ha="left", va="baseline",
                  fontsize=15 * font_scale, color="#364352")
    ax.yaxis.set_label_coords(0, 1.055)
    ax.tick_params(axis="x", labelsize=18 * font_scale, length=0, pad=11, colors="#364352")
    ax.tick_params(axis="y", labelsize=13 * font_scale, length=0, pad=8, colors="#637082")
    ax.spines[:].set_visible(False)
    legend = None
    if show_legend:
        legend = add_aligned_legend(ax, handles, font_scale=font_scale)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bounds = ax.get_window_extent(renderer)
    label_bounds = ax.yaxis.label.get_window_extent(renderer)
    assert label_bounds.y0 > axes_bounds.y1
    if legend is not None:
        verify_legend_alignment(ax)
    assert not ax.get_title() and not fig.texts
    assert all(not spine.get_visible() for spine in ax.spines.values())
    assert ax.yaxis.label.get_rotation() == 0
    assert point_count == sum(data[key].size for key in keys)
    for ticks, limits, coordinate in (
        (ax.get_xticklabels(), ax.get_xlim(), 0),
        (ax.get_yticklabels(), ax.get_ylim(), 1),
    ):
        for tick in ticks:
            # Locators also create tick artists beyond the displayed range.
            if tick.get_visible() and limits[0] <= tick.get_position()[coordinate] <= limits[1]:
                bounds = tick.get_window_extent(renderer)
                assert fig.bbox.contains(bounds.x0, bounds.y0)
                assert fig.bbox.contains(bounds.x1, bounds.y1)
    return fig, point_count


def tightly_cropped_pdf(fig):
    """Measure rendered PDF ink, including Fontin Sans glyph overhangs."""
    full_page = BytesIO()
    fig.savefig(full_page, format="pdf", facecolor="white")
    measured = subprocess.run(
        ["rungs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=bbox", "-"],
        input=full_page.getvalue(), capture_output=True, check=True,
    )
    bounds = re.findall(
        rb"%%HiResBoundingBox: ([\d.-]+) ([\d.-]+) ([\d.-]+) ([\d.-]+)",
        measured.stderr,
    )
    if len(bounds) != 1:
        raise ValueError("Expected one rendered PDF page bounding box")
    coordinates = np.array([float(value) for value in bounds[0]]) / 72
    crop = Bbox.from_extents(*coordinates).padded(0.01)
    buffer = BytesIO()
    fig.savefig(buffer, format="pdf", facecolor="white",
                bbox_inches=crop, pad_inches=0)
    return buffer.getvalue()


def assert_layout(fig, *, font_scale=FONT_SCALE, legend_fontsize=None):
    if legend_fontsize is None:
        legend_fontsize = 12 * font_scale
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        assert ax.yaxis.label.get_fontsize() == 15 * font_scale
        assert ax.yaxis.label.get_rotation() == 0
        assert not ax.get_title() and not ax.spines["bottom"].get_visible()
        if ax.get_legend() is not None:
            verify_legend_alignment(ax)
            assert all(text.get_fontsize() == legend_fontsize for text in ax.get_legend().get_texts())
        for ticks, limits, coordinate in (
            (ax.get_xticklabels(), ax.get_xlim(), 0),
            (ax.get_yticklabels(), ax.get_ylim(), 1),
        ):
            previous = None
            for text in ticks:
                if not text.get_visible() or not limits[0] <= text.get_position()[coordinate] <= limits[1]:
                    continue
                bounds = text.get_window_extent(renderer)
                assert fig.bbox.contains(bounds.x0, bounds.y0)
                assert fig.bbox.contains(bounds.x1, bounds.y1)
                if previous is not None:
                    assert not bounds.overlaps(previous), "Tick labels overlap"
                previous = bounds
        bounds = ax.yaxis.label.get_window_extent(renderer)
        assert fig.bbox.contains(bounds.x0, bounds.y0)
        assert fig.bbox.contains(bounds.x1, bounds.y1)
    assert not fig.texts
