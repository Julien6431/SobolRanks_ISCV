# %%

METHODS = {
    "ref_values": {
        "label": "Valeur de référence",
        "color": "red",
        "is_reference": True,
    },
    "iscv_ranks": {
        "label": "Rangs IS-CV",
        "color": "#FF00FF",
    },
    "meaiscv_ranks": {
        "label": "Rangs MEaISCV",
        "color": "#FF00B3",
    },
    "ranks": {
        "label": "Rangs",
        "color": "#00FF00",
    },
    "pick_freeze": {
        "label": "Pick-Freeze",
        "color": "#FFFF00",
    },
}


# %%
def style_boxplot(bp, face_color, median_color="black"):
    """Applique un style cohérent à un boxplot matplotlib."""
    for box in bp["boxes"]:
        box.set_facecolor(face_color)

    for whisker in bp["whiskers"]:
        whisker.set(color="#8B008B", linewidth=1.5)

    for cap in bp["caps"]:
        cap.set(color="#8B008B", linewidth=2)

    for median in bp["medians"]:
        median.set(color=median_color, linewidth=3)


# %%

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot_boxplots(
    data,
    methods=METHODS,
    title=None,
    figsize=(12, 12),
    box_width=0.51,
    legend_loc="upper left",
):
    """
    Trace des boxplots groupés pour plusieurs méthodes.

    Parameters
    ----------
    data : dict[str, np.ndarray]
        Dictionnaire {nom_methode: array (J, N)}
    methods : dict
        Configuration des méthodes (label, couleur, position, etc.)
    """

    methods = {k: v for k, v in methods.items() if k in data}

    if len(methods) == 0:
        raise ValueError("No data to plot")

    J = next(iter(data.values())).shape[0]
    if "ref_values" in methods:
        reference_key = next(
            key for key, cfg in methods.items() if cfg.get("is_reference", False)
        )
        reference_values = data[reference_key]

    nb_methods = len(methods)
    group_positions = np.arange(J) * (nb_methods + 1)

    fig, ax = plt.subplots(figsize=figsize)

    # Labels S_i
    xlabels = [f"$S_{{{i}}}$" for i in range(1, J + 1)]

    legend_handles = []
    legend_labels = []

    # for key, cfg in methods.items():
    for i, key in enumerate(methods):
        cfg = methods[key]
        if cfg.get("is_reference", False):
            continue
        values = data[key]
        # pos = box_width * (cfg["position"] + group_positions)
        pos = box_width * (i + 1 + group_positions)

        bp = ax.boxplot(
            values.T,
            positions=pos,
            widths=box_width,
            patch_artist=True,
            sym="k+",
        )

        median_color = cfg["color"] if cfg.get("is_reference", False) else "black"
        style_boxplot(bp, cfg["color"], median_color)

        legend_handles.append(bp["boxes"][0])
        legend_labels.append(cfg["label"])

    if "ref_values" in methods:
        ref_cfg = methods[reference_key]
        # ref_x = box_width * (group_positions + ref_cfg["position"])
        ref_x = box_width * (group_positions + 1)

        hl = ax.hlines(
            reference_values,
            ref_x - box_width / 2,
            ref_x + box_width / 2,
            color=ref_cfg["color"],
            linewidth=4,
            label=ref_cfg["label"],
        )

        legend_handles.append(Line2D([0], [0], color=ref_cfg["color"], linewidth=4))
        legend_labels.append(ref_cfg["label"])

    # Centrage des ticks
    tick_positions = box_width * (group_positions + nb_methods / 2 + 0.5)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(xlabels)

    ax.tick_params(axis="x", labelsize=30)
    ax.tick_params(axis="y", labelsize=30)

    ax.legend(legend_handles, legend_labels, loc=legend_loc, fontsize=10)

    if title:
        ax.set_title(title, fontsize=28)

    return fig, ax


J = 5
N = 100

np.random.seed(42)

data = {
    "ref_values": np.random.rand(J),
    "pick_freeze": np.random.rand(J, N),
    "ranks": np.random.rand(J, N),
    "iscv_ranks": np.random.rand(J, N),
    "meaiscv_ranks": np.random.rand(J, N),
}

fig, ax = plot_boxplots(data, METHODS, title="Comparaison des estimateurs")
plt.show()

# %%
