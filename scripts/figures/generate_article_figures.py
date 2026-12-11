"""Draw the article figures that are not plain run figures.

    uv run python scripts/figures/generate_article_figures.py [--output DIR]

The figures are written to logs/global_figures/ by default:

- fire_spread_latent_sobol_comparison_optis.pdf: first-order indices alone
  (Pick-Freeze left out, for readability) and jointly with the total-order
  indices, vertical axis truncated to [-0.3, 0.7],
- fire_spread_latent_indep_shapley.pdf and fire_spread_latent_rho-0.8_shapley.pdf,
- exp_function_dim10_shapley_combined.pdf,
- sobol_g_shapley_combined.pdf, whose older ``mc_knn`` estimator is drawn as
  Pick-Freeze kNN, with the colour of the other figures.

The Sobol comparisons of the other models come from
generate_global_sobol_comparisons.py (``--add-first <runs> --suffix optis``).
The runs below are the article's, in logs/.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from generate_global_sobol_comparisons import draw_comparison, load_pair
from generate_run_figures import LOGS_DIR, ROOT, run_panels

from gsa_iscv.numerical_examples.reference_indices import REF_VALUES_DIR
from gsa_iscv.utils.figure_style import configure_figure_style
from gsa_iscv.utils.plot_figures import (
    METHODS,
    assert_layout,
    make_panels,
    panel_figures,
    save_figure_pdf,
)

FIRE_SOBOL = (
    "fire_spread_latent_sobol_2026-12-07_16-38-32",  # first-order indices alone
    "fire_spread_latent_sobol_total_2026-12-08_10-21-02",  # joint estimation
    "fire_spread_latent_sobol_pf_optis_2026-12-08_09-53-47",  # Pick-Freeze, optimal IS
)
# Figure name: (reference file, {estimator: run}).
SHAPLEY = {
    "fire_spread_latent_indep": (
        "fire_spread_latent_shapley_N1000000_seed42_batches.npz",
        {
            "mc_knn_std": "fire_spread_latent_shapley_mc_2026-12-07_17-08-31",
            "iscv_knn": "fire_spread_latent_shapley_iscv_2026-12-07_17-07-34",
        },
    ),
    "fire_spread_latent_rho-0.8": (
        "fire_spread_latent_rho-0.8_shapley_N1000000_seed42_batches.npz",
        {
            "mc_knn_std": "fire_spread_latent_shapley_rho-0.8_mc_2026-12-07_20-47-36",
            "iscv_knn": "fire_spread_latent_shapley_rho-0.8_iscv_2026-12-07_20-47-36",
        },
    ),
    "exp_function_dim10": (
        "exp_function_sobol_first_theoretical_dim10.npz",
        {
            "mc": "exp_function_shapley_dim10_mc_2026-12-08_11-04-07",
            "mc_knn_std": "exp_function_shapley_dim10_mc_knn_std_2026-12-08_11-04-10",
            "iscv_knn": "exp_function_shapley_dim10_iscv_knn_2026-12-08_11-04-12",
        },
    ),
}
SOBOL_G_SHAPLEY = "sobol_g_shapley_2026-10-08_12-42-51"


def fire_sobol_comparison():
    first, joint, dimensions, labels, joint_labels = load_pair(
        "fire_spread_latent", *FIRE_SOBOL[:2], extra_first=FIRE_SOBOL[2:]
    )
    first.pop("pick_freeze")  # Pick-Freeze in the joint panel only
    fig, _, _ = draw_comparison(first, joint, dimensions, labels, joint_labels)
    fig.axes[0].set_ylim(-0.3, 0.7)  # hides a few Pick-Freeze total-order estimates
    return [("fire_spread_latent_sobol_comparison_optis.pdf", fig)]


def shapley_figures():
    figures = []
    for name, (reference_file, runs) in SHAPLEY.items():
        data = {
            key: np.load(LOGS_DIR / run / "predictions" / f"{key}.npy")
            for key, run in runs.items()
        }
        reference = np.load(REF_VALUES_DIR / reference_file)["values"]
        dim = reference.size
        for file_name, fig, _ in panel_figures(name, make_panels("shapley", data, dim, reference)):
            figures.append((file_name, fig))

    methods = {key: dict(value) for key, value in METHODS.items()}
    methods["mc_knn"].update(label=METHODS["mc_knn_std"]["label"],
                             color=METHODS["mc_knn_std"]["color"])
    name, panels = run_panels(LOGS_DIR / SOBOL_G_SHAPLEY)
    for file_name, fig, _ in panel_figures(name, panels, methods=methods):
        figures.append((file_name, fig))
    return figures


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=ROOT / "logs" / "global_figures")
    args = parser.parse_args()

    configure_figure_style()
    figures = fire_sobol_comparison() + shapley_figures()
    for _, fig in figures[1:]:
        assert_layout(fig)
    args.output.mkdir(parents=True, exist_ok=True)
    for file_name, fig in figures:
        save_figure_pdf(fig, args.output / file_name)
        plt.close(fig)
        print(args.output / file_name)


if __name__ == "__main__":
    main()
