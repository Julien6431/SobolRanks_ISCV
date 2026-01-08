import numpy as np
import matplotlib.pyplot as plt

correspondance1 = {
    "ref_values": {"label": "Valeur de Reference"},
    "pick_freeze": {"label": "Pick-Freeze", "color": "#FFFF00", "position": 5},
    "ranks": {"label": "Rangs", "color": "#00FF00", "position": 4},
    "iscv_ranks": {"label": "Rangs IS-CV", "color": "#FF00FF", "position": 2},
    "meaiscv_ranks": {
        "label": "Rangs MEaISCV",
        "color": "#FF00B3",
        "position": 3,
    },
}

# correspondance2 = {
#     "ref_values": {"label": "Valeur de référence"},
#     "MC_ind": {"label": "multi-MC", "color": "#FFFF00", "position": 4},
#     "MC_mixt": {"label": "multi-IS", "color": "#00FF00", "position": 3},
#     "CV": {"label": "ME-aISCV", "color": "#FF00FF", "position": 2},
# }


# correspondance3 = {
#     "ref_values": {"label": "Reference value            "},
#     "MC": {"label": "Monte-Carlo", "color": "#FFFF00", "position": 3},
#     "CV": {"label": "ME-aISCV", "color": "#FF00FF", "position": 2},
# }

# correspondance4 = {
#     "ref_values": {"label": "Reference value                "},
#     "MC": {"label": "Monte-Carlo", "color": "#FFFF00", "position": 4},
#     "CVSG": {"label": "ME-aISCV SG", "color": "#FF00FF", "position": 2},
#     "CVGM": {"label": "ME-aISCV GM", "color": "#00FF00", "position": 3},
# }


def customize_boxplot(bp, face_color):
    for patch in bp["boxes"]:
        patch.set_facecolor(face_color)
    for whisker in bp["whiskers"]:
        whisker.set(color="#8B008B", linewidth=1.5)
    for cap in bp["caps"]:
        cap.set(color="#8B008B", linewidth=2)
    for median in bp["medians"]:
        median.set(color="black", linewidth=3)


def plot_boxplots(data, title=None):
    """


    Parameters
    ----------
    file : TYPE
        DESCRIPTION.
    title : TYPE
        DESCRIPTION.
    ylim : TYPE, optional
        DESCRIPTION. The default is (0,1).

    Returns
    -------
    fig : TYPE
        DESCRIPTION.
    ax : TYPE
        DESCRIPTION.

    """

    # data = np.load(file)
    # data = dict(data)

    nb_data = len(data)

    reference_values = data["ref_values"]
    J = len(reference_values)

    positions = np.array([(nb_data + 1) * i for i in range(J)])

    fig, ax = plt.subplots(figsize=(12, 12))
    # plt.rcParams["font.weight"] = "bold"
    # plt.rcParams["axes.labelweight"] = "bold"

    boxplots = np.zeros(nb_data, dtype=object)
    max_char = max(
        [len(correspondance1[dic]["label"]) for dic in list(correspondance1.keys())]
    )
    legends = np.zeros(nb_data, dtype="<U" + str(max_char))

    if J < 10:
        labels = [f"$S_{i}$" for i in range(1, J + 1)]
    elif J == 10:
        labels = [f"$S_{i}$" for i in range(1, J)] + ["$S_{10}$"]

    bp_ref = ax.boxplot(
        reference_values.reshape((1, -1)),
        positions=0.51 * (1 + positions),
        labels=labels,
        patch_artist=True,
    )

    boxplots[0] = bp_ref["boxes"][0]
    legends[0] = "Valeur de référence"

    customize_boxplot(bp_ref, "red")
    for median in bp_ref["medians"]:
        median.set(color="red", linewidth=3)

    for label, dat in data.items():
        if label != "ref_values":
            dic_currlabel = correspondance1[label]
            bp = ax.boxplot(
                dat,
                sym="k+",
                positions=0.51 * (dic_currlabel["position"] + positions),
                patch_artist=True,
            )
            customize_boxplot(bp, dic_currlabel["color"])

            boxplots[dic_currlabel["position"] - 1] = bp["boxes"][0]
            legends[dic_currlabel["position"] - 1] = dic_currlabel["label"]

    ax.legend(list(boxplots), list(legends), loc="upper left", fontsize="20")

    loc_xticks = [
        0.51 + 0.51 * (nb_data // 2) + (nb_data + 1) * 0.51 * i for i in range(J)
    ]

    ax.set_xticks(loc_xticks)
    ax.tick_params(axis="x", labelsize="30")
    ax.tick_params(axis="y", labelsize="30")

    return fig, ax


# fig, ax = plot_boxplots(
#     "numerical_tests/data/cantilever_beam.npz",
#     "Boxplots Sobol indices Cantilever beam",
#     nb_fig=1,
# )
# fig.savefig("Figures/Cantilever_beam_Sobol.pdf", bbox_inches="tight", dpi=700)

# fig, ax = plot_boxplots(
#     "numerical_tests/data/sobol_g.npz",
#     "Boxplots Sobol indices Cantilever beam",
#     nb_fig=1,
# )
# fig.savefig("Figures/sobol_g.pdf", bbox_inches="tight", dpi=700)

# fig, ax = plot_boxplots(
#     "numerical_tests/data/sobol_g.npz",
#     "Boxplots Sobol indices",
# )
# fig.savefig("Figures/sobol_g.pdf", bbox_inches="tight", dpi=700)
