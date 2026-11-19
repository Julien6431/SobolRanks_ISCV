"""Article-style figures of repeated sensitivity-index estimations.

Each estimator is drawn as a boxplot overlaid with its jittered estimations;
the reference value is a dashed line and the legend sits on the header row,
next to the horizontal y label. ``panel_figures`` builds the figures of an
experiment (first-order, first/total-order or Shapley indices) and
``save_figure_pdf`` writes them, tightly cropped with Ghostscript when it is
available.
"""

import re
import shutil
import subprocess
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

from .figure_style import configure_figure_style

FONT_SCALE = 4 / 3
REFERENCE_KEY = "ref_values"
REFERENCE_COLOR = "#404852"
REFERENCE_STYLE = (0, (4, 3))
SEPARATOR_COLOR = "#D4DBE3"

# Label and colour of every estimator; boxes are drawn in this order. The
# colours of neighbouring boxes are checked for colour-vision-deficiency
# separation on a white background.
METHODS = {
    # Sobol estimators
    "iscv_ranks": {"label": "Ranks IS-CV", "color": "#2878B5"},
    "cv_ranks": {"label": "Ranks CV only", "color": "#C8443F"},
    "is_ranks": {"label": "Ranks IS only", "color": "#B8860B"},
    "meaiscv_ranks": {"label": "Ranks MEaISCV", "color": "#9463B5"},
    "ranks": {"label": "Ranks", "color": "#29978C"},
    "pick_freeze": {"label": "Pick–Freeze", "color": "#D88030"},
    "optis_ranks": {"label": "Ranks optimal IS", "color": "#A23B72"},
    # Shapley estimators
    "iscv_knn": {"label": "IS-CV kNN", "color": "#2878B5"},
    # Separated from its blue and teal neighbours (iscv_knn, mc_knn), but too
    # close to the red of cv_knn: not meant to be drawn with the ablations.
    "iscv_knn_centred": {"label": "IS-CV kNN (centred)", "color": "#A23B72"},
    "cv_knn": {"label": "CV kNN only", "color": "#C8443F"},
    "is_knn": {"label": "IS kNN only", "color": "#B8860B"},
    "mc_knn_std": {"label": "MC kNN (standardised)", "color": "#8F4F1C"},
    "mc_knn": {"label": "MC kNN", "color": "#29978C"},
    "mc": {"label": "MC", "color": "#D88030"},
}

TEMPLATES = {
    "first": "$S_{{{i}}}$",
    "total": "$S_{{{i}}}^T$",
    "shapley": "$Sh_{{{i}}}$",
}


def reference_handle():
    return Line2D(
        [0], [0], color=REFERENCE_COLOR, linewidth=1.5,
        linestyle=REFERENCE_STYLE, label="Reference value",
    )


def method_handles(keys, methods=None):
    methods = METHODS if methods is None else methods
    return [
        Patch(facecolor=to_rgba(methods[key]["color"], 0.20),
              edgecolor=methods[key]["color"], linewidth=1.25,
              label=methods[key]["label"])
        for key in methods if key in keys
    ]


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


def render(data, template, *, methods=None, ax=None, show_legend=True,
           ylabel_suffix="", xlabels=None, ylabel=None, font_scale=1.0):
    """Boxplots with jittered points of repeated estimations on one axis.

    ``data`` maps estimator keys to ``(n_rep, J)`` arrays and may hold a
    ``"ref_values"`` vector of length ``J``. Returns ``(fig, n_points)``.
    """
    methods = METHODS if methods is None else methods
    keys = [key for key in methods if key in data]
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
        color = methods[key]["color"]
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
            color=REFERENCE_COLOR, linewidth=1.5, linestyles=REFERENCE_STYLE, zorder=6,
        )
        np.testing.assert_array_equal(
            [segment[0, 1] for segment in lines.get_segments()], reference
        )
        handles.append(reference_handle())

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


def draw_single(data, template, *, methods=None, font_scale=FONT_SCALE):
    """One panel: first-order Sobol indices or Shapley effects."""
    configure_figure_style()
    return render(data, template, methods=methods, font_scale=font_scale)


def draw_sobol(first, total, *, methods=None, font_scale=FONT_SCALE):
    """First- and total-order indices side by side on one axis."""
    configure_figure_style()
    data = {
        key: np.concatenate((first[key], total[key]), axis=1)
        for key in first if key != REFERENCE_KEY
    }
    if REFERENCE_KEY in first and REFERENCE_KEY in total:
        data[REFERENCE_KEY] = np.concatenate((first[REFERENCE_KEY], total[REFERENCE_KEY]))
    dimensions = next(v.shape[1] for k, v in first.items() if k != REFERENCE_KEY)
    labels = [TEMPLATES["first"].format(i=i) for i in range(1, dimensions + 1)]
    labels += [TEMPLATES["total"].format(i=i) for i in range(1, dimensions + 1)]
    fig, ax = plt.subplots(figsize=(max(13.5, 2 * dimensions * 0.85), 6.3))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.12, top=0.90)
    ax.axvline(dimensions + 0.5, color=SEPARATOR_COLOR, linewidth=0.9,
               linestyle=(0, (3, 4)), zorder=0)
    _, count = render(data, TEMPLATES["first"], methods=methods, ax=ax,
                      xlabels=labels, ylabel="Sobol index", font_scale=font_scale)
    assert [text.get_text() for text in ax.get_xticklabels()] == labels
    return fig, count


def draw_shapley(full, zoom, *, methods=None, font_scale=FONT_SCALE):
    """Shapley effects with all methods (top) and without MC (bottom)."""
    configure_figure_style()
    template = TEMPLATES["shapley"]
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 9.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.075, top=0.90, hspace=0.29)
    _, full_count = render(full, template, methods=methods, ax=axes[0],
                           show_legend=False, ylabel_suffix=" (all methods)",
                           font_scale=font_scale)
    _, zoom_count = render(zoom, template, methods=methods, ax=axes[1],
                           show_legend=False, ylabel_suffix=" (without MC)",
                           font_scale=font_scale)
    handles = method_handles(full, methods)
    if REFERENCE_KEY in full:
        handles.append(reference_handle())
    add_aligned_legend(axes[0], handles, font_scale=font_scale)
    return fig, full_count + zoom_count


def _with_reference(data, reference):
    data = dict(data)
    if reference is not None:
        data[REFERENCE_KEY] = np.asarray(reference, dtype=float)
    return data


def make_panels(kind, data, dim, reference=None, reference_total=None):
    """Split raw predictions into the panels to draw.

    ``kind`` is ``"sobol_first"``, ``"sobol_total"`` or ``"shapley"``;
    sobol_total predictions hold the first-order then the total-order indices
    (``2 * dim`` columns). References are drawn on the first/total figure only
    when both orders are known.
    """
    if kind == "shapley":
        return {"shapley": _with_reference(data, reference)}
    if kind == "sobol_total" and all(v.shape[1] == 2 * dim for v in data.values()):
        first = {key: values[:, :dim] for key, values in data.items()}
        total = {key: values[:, dim:] for key, values in data.items()}
        if reference is not None and reference_total is not None:
            first[REFERENCE_KEY] = np.asarray(reference, dtype=float)
            total[REFERENCE_KEY] = np.asarray(reference_total, dtype=float)
        return {"first": first, "total": total}
    first = {key: values[:, :dim] for key, values in data.items()}
    return {"first": _with_reference(first, reference)}


def panel_figures(name, panels, *, methods=None):
    """Return ``[(file_name, fig, n_points)]`` for the panels of one run."""
    if "shapley" in panels:
        full = panels["shapley"]
        estimators = [key for key in full if key != REFERENCE_KEY]
        if "mc" in estimators and len(estimators) > 1:
            zoom = {key: value for key, value in full.items() if key != "mc"}
            fig, count = draw_shapley(full, zoom, methods=methods)
            return [(f"{name}_shapley_combined.pdf", fig, count)]
        fig, count = draw_single(full, TEMPLATES["shapley"], methods=methods)
        return [(f"{name}_shapley.pdf", fig, count)]
    if "total" in panels:
        fig, count = draw_sobol(panels["first"], panels["total"], methods=methods)
        return [(f"{name}_sobol_combined.pdf", fig, count)]
    fig, count = draw_single(panels["first"], TEMPLATES["first"], methods=methods)
    return [(f"{name}_first_order.pdf", fig, count)]


def ghostscript_executable():
    names = ("rungs", "gswin64c", "gswin32c", "gs")
    return next((name for name in names if shutil.which(name)), None)


def figure_pdf_bytes(fig):
    """PDF bytes cropped to the rendered ink, Fontin Sans overhangs included.

    Falls back to Matplotlib's tight bounding box when Ghostscript is missing.
    """
    ghostscript = ghostscript_executable()
    buffer = BytesIO()
    if ghostscript is None:
        fig.savefig(buffer, format="pdf", facecolor="white", bbox_inches="tight")
        return buffer.getvalue()
    full_page = BytesIO()
    fig.savefig(full_page, format="pdf", facecolor="white")
    measured = subprocess.run(
        [ghostscript, "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=bbox", "-"],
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
    fig.savefig(buffer, format="pdf", facecolor="white",
                bbox_inches=crop, pad_inches=0)
    return buffer.getvalue()


def save_figure_pdf(fig, path):
    path.write_bytes(figure_pdf_bytes(fig))
