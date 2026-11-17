import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .figure_style import configure_figure_style

# Display settings of every estimator, Sobol and Shapley alike. Only the keys
# present in the plotted data are used, in the order of this dictionary.
METHODS = {
    "ref_values": {
        "label": "Reference value",
        "color": "red",
        "is_reference": True,
    },
    # Sobol estimators
    "iscv_ranks": {
        "label": "Ranks IS-CV",
        "color": "#FF00FF",
    },
    "meaiscv_ranks": {
        "label": "Ranks MEaISCV",
        "color": "#FF00B3",
    },
    "ranks": {
        "label": "Ranks",
        "color": "#00FF00",
    },
    "pick_freeze": {
        "label": "Pick–Freeze",
        "color": "#FFFF00",
    },
    "cv_ranks": {
        "label": r"Ranks CV ($g=f_X$)",
        "color": "#00BFFF",
    },
    "is_ranks": {
        "label": r"Ranks IS ($g \approx g_{\mathrm{opt}}$)",
        "color": "#FF8C00",
    },
    # Shapley estimators
    "mc": {
        "label": "MC",
        "color": "#FFFF00",
    },
    "mc_knn": {
        "label": "MC kNN",
        "color": "#00FF00",
    },
    "mc_knn_std": {
        "label": "MC kNN (standardised)",
        "color": "#00A0A0",
    },
    "iscv_knn": {
        "label": "IS-CV kNN",
        "color": "#FF00FF",
    },
    "cv_knn": {
        "label": r"CV kNN ($g=f_X$)",
        "color": "#00BFFF",
    },
    "is_knn": {
        "label": r"IS kNN ($g \approx g_{\mathrm{opt}}$)",
        "color": "#FF8C00",
    },
}


def style_boxplot(bp, face_color, median_color="black"):
    for box in bp["boxes"]:
        box.set_facecolor(face_color)

    for whisker in bp["whiskers"]:
        whisker.set(color="#8B008B", linewidth=1.5)

    for cap in bp["caps"]:
        cap.set(color="#8B008B", linewidth=2)

    for median in bp["medians"]:
        median.set(color=median_color, linewidth=3)


def plot_boxplots(
    data,
    methods=None,
    title=None,
    figsize=(12, 12),
    box_width=0.51,
    legend_loc="lower center",
    xlabel_template="$S_{{{i}}}$",
    legend_fontsize=26,
    legend_bbox_to_anchor=(0.5, 1.02),
    legend_ncols=2,
):
    """Grouped boxplots of repeated estimations, one group per index.

    ``data`` maps a method key to an array of shape ``(n_rep, J)``; the
    reference entry (``is_reference``) is a vector of length ``J``.
    """
    if methods is None:
        methods = METHODS
    methods = {k: v for k, v in methods.items() if k in data}

    if len(methods) == 0:
        raise ValueError("No data to plot")

    reference_key = next(
        (key for key, cfg in methods.items() if cfg.get("is_reference", False)),
        None,
    )

    first_val = next(iter(data.values()))
    J = first_val.shape[0] if first_val.ndim == 1 else first_val.shape[1]
    nb_methods = len(methods)
    group_positions = np.arange(J) * (nb_methods + 1)

    configure_figure_style()
    fig, ax = plt.subplots(figsize=figsize)

    legend_handles = []
    legend_labels = []

    for i, (key, cfg) in enumerate(methods.items()):
        if key == reference_key:
            continue
        bp = ax.boxplot(
            data[key],
            positions=box_width * (i + 1 + group_positions),
            widths=box_width,
            patch_artist=True,
            sym="k+",
        )
        style_boxplot(bp, cfg["color"])

        legend_handles.append(bp["boxes"][0])
        legend_labels.append(cfg["label"])

    if reference_key is not None:
        ref_cfg = methods[reference_key]
        ref_x = box_width * (group_positions + 1)
        ax.hlines(
            data[reference_key],
            ref_x - box_width / 2,
            ref_x + box_width / 2,
            color=ref_cfg["color"],
            linewidth=4,
        )
        legend_handles.append(Line2D([0], [0], color=ref_cfg["color"], linewidth=4))
        legend_labels.append(ref_cfg["label"])

    ax.set_xticks(box_width * (group_positions + nb_methods / 2 + 0.5))
    ax.set_xticklabels([xlabel_template.format(i=i) for i in range(1, J + 1)])
    ax.tick_params(axis="both", labelsize=30)

    ax.legend(
        legend_handles,
        legend_labels,
        loc=legend_loc,
        bbox_to_anchor=legend_bbox_to_anchor,
        fontsize=legend_fontsize,
        ncols=min(legend_ncols, len(legend_handles)),
        frameon=False,
    )

    if title:
        legend_rows = int(np.ceil(len(legend_handles) / legend_ncols))
        ax.set_title(title, fontsize=28, pad=legend_rows * legend_fontsize * 1.5 + 24)

    return fig, ax
