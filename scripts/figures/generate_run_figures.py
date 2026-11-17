"""Draw the article-style figures of experiment runs from saved predictions.

Experiments already save these figures at the end of a run; use this script to
redraw them (after a style change, or to add a reference line):

    uv run python scripts/figures/generate_run_figures.py logs/<run> [...]
    uv run python scripts/figures/generate_run_figures.py logs/<run> \\
        --reference gsa_iscv/numerical_examples/ref_values/<file>.npz
    uv run python scripts/figures/generate_run_figures.py logs/<new run> \
        --merge logs/<existing run>
    uv run python scripts/figures/generate_run_figures.py --all

Reference values come from ``--reference`` (an .npz written by
scripts/compute_reference_indices.py), else from the registry of historical
runs below, else from predictions/ref_values.npy.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from gsa_iscv.numerical_examples.reference_indices import (
    REF_VALUES_DIR,
    load_reference_vector,
    sobol_g_gaussian_indices,
    split_reference,
)
from gsa_iscv.utils.plot_figures import (
    REFERENCE_KEY,
    TEMPLATES,
    assert_layout,
    draw_single,
    make_panels,
    panel_figures,
    save_figure_pdf,
)

ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = ROOT / "logs"

# Reference files used for the historical runs of the article.
REFERENCE_FILES = {
    "cantilever_beam_sobol_2026-10-07_07-25-33":
        "cantilever_beam_sobol_total_N1000000_seed42_auto.npz",
    "cantilever_beam_sobol_2026-10-08_07-34-48":
        "cantilever_beam_sobol_total_N1000000_seed42_auto.npz",
    "cantilever_beam_shapley_2026-10-07_11-14-53":
        "cantilever_beam_shapley_N1000000_seed42_auto.npz",
    "exp_function_sobol_2026-10-07_07-54-59":
        "exp_function_sobol_total_N100000_seed42_dim10.npz",
    "exp_function_sobol_2026-10-07_08-44-40":
        "exp_function_sobol_total_N1000000_seed42_dim6.npz",
    "exp_function_sobol_2026-10-08_07-37-36":
        "exp_function_sobol_first_theoretical_dim10.npz",
    # Additive model with independent inputs: Shapley effects = first-order indices.
    "exp_function_shapley_2026-10-08_07-55-08":
        "exp_function_sobol_first_theoretical_dim6.npz",
}
# Sobol-G runs with Gaussian inputs, whose indices are known analytically.
THEORETICAL_G_RUNS = {
    "sobol_g_sobol_2026-10-08_12-24-37",
    "sobol_g_sobol_2026-10-08_12-28-13",
    "sobol_g_shapley_2026-10-08_12-42-51",
}
# Repetitions left out of the figures only (the predictions are kept).
PLOTTING_EXCLUSIONS = {
    ("cantilever_beam_sobol_2026-10-08_07-34-48", "iscv_ranks"): [52],
}
# Figure file names of runs drawn before the current naming scheme.
LEGACY_FIGURE_NAMES = {
    "cantilever_beam": "cantilever_beam.pdf",
    "cantilever_beam_sobol_2026-10-08_07-34-48": "cantilever_beam_first_order_only.pdf",
    "exp_function_sobol_2026-10-08_07-37-36": "exp_function_first_order_only.pdf",
    "sobol_g_sobol_2026-10-08_12-24-37": "sobol_g_first_order_only.pdf",
}


def load_setup(run):
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    setup = next(cfg[key] for key in ("setup", "pipeline", "experiment") if key in cfg)
    test_case = cfg.get("test_case") or setup.test_case
    if "shapley" in str(setup.get("_target_", "")).lower():
        kind = "shapley"
    else:
        kind = setup.get("method", {}).get("kind", "sobol_first")
    return setup, test_case, kind


def load_predictions(run, setup):
    data = {}
    for estimator in setup.estimators:
        path = run / "predictions" / f"{estimator}.npy"
        if not path.exists():
            continue  # Some early runs stopped before all estimators completed.
        values = np.load(path, allow_pickle=False)
        if values.ndim != 2:
            raise ValueError(f"Expected a 2D prediction array: {path}")
        excluded = PLOTTING_EXCLUSIONS.get((run.name, estimator), [])
        data[estimator] = np.delete(values, excluded, axis=0) if excluded else values
    return data


def run_references(run, test_case, kind, dim, reference_path=None):
    if reference_path is not None:
        return split_reference(load_reference_vector(reference_path, kind), kind, dim)
    if run.name in THEORETICAL_G_RUNS:
        if kind == "shapley":
            return sobol_g_gaussian_indices(test_case.a, "shapley"), None
        return (
            sobol_g_gaussian_indices(test_case.a, "first"),
            sobol_g_gaussian_indices(test_case.a, "total"),
        )
    if run.name in REFERENCE_FILES:
        values = load_reference_vector(REF_VALUES_DIR / REFERENCE_FILES[run.name], kind)
        return split_reference(values, kind, dim)
    path = run / "predictions" / f"{REFERENCE_KEY}.npy"
    if path.exists():
        return split_reference(np.load(path, allow_pickle=False), kind, dim)
    return None, None


def run_panels(run, reference_path=None, merge=()):
    """Return ``(test-case name, panels)`` of a run directory.

    Predictions of the ``merge`` runs are added for the estimators the run
    does not have, so that new estimators can be compared with saved ones.
    """
    setup, test_case, kind = load_setup(run)
    data = load_predictions(run, setup)
    if not data:
        raise ValueError(f"No predictions found in {run}")
    for other in merge:
        other_setup, other_case, other_kind = load_setup(other)
        if (other_case.name, other_kind) != (test_case.name, kind):
            raise ValueError(f"{other} is not the same experiment as {run}")
        for estimator, values in load_predictions(other, other_setup).items():
            data.setdefault(estimator, values)
    dims = {values.shape[1] for values in data.values()}
    if len(dims) != 1:
        raise ValueError(f"Inconsistent prediction dimensions in {run}")
    dim = dims.pop() // (2 if kind == "sobol_total" else 1)
    reference, reference_total = run_references(run, test_case, kind, dim, reference_path)
    return test_case.name, make_panels(kind, data, dim, reference, reference_total)


def notebook_figures(folder):
    """The older notebook figures, drawn from their saved NPZ archives."""
    keys = {
        "ref_values": REFERENCE_KEY,
        "sobolPF": "pick_freeze",
        "sobolRanks": "ranks",
        "sobolRanksISCV": "iscv_ranks",
        "sobolRanksMEaISCV": "meaiscv_ranks",
    }
    for pdf in sorted((folder / "Figures").glob("*.pdf")):
        with np.load(folder / "data" / f"{pdf.stem}.npz") as archive:
            data = {key: archive[source].copy() for source, key in keys.items()}
        fig, count = draw_single(data, TEMPLATES["first"])
        yield pdf, fig, count


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories")
    parser.add_argument("--all", action="store_true", help=f"All runs in {LOGS_DIR}")
    parser.add_argument("--reference", type=Path, help="Reference-value .npz file")
    parser.add_argument("--merge", type=Path, action="append", default=[],
                        help="Run whose predictions are added for the missing "
                             "estimators (repeatable)")
    parser.add_argument("--notebooks", action="store_true",
                        help="Also redraw notebooks/Figures from notebooks/data")
    args = parser.parse_args()
    if (args.reference or args.merge) and (args.all or len(args.runs) != 1):
        parser.error("--reference and --merge apply to a single run")

    runs = list(args.runs)
    if args.all:
        runs += sorted(path.parent.parent for path in LOGS_DIR.glob("*/predictions/*.npy"))
    runs = list(dict.fromkeys(run.resolve() for run in runs))
    if not runs and not args.notebooks:
        parser.error("give run directories, --all or --notebooks")

    # Draw and check every figure before writing any of them.
    pending = []
    for run in runs:
        name, panels = run_panels(run, args.reference, [m.resolve() for m in args.merge])
        for file_name, fig, count in panel_figures(name, panels):
            assert_layout(fig)
            target = run / "figures" / LEGACY_FIGURE_NAMES.get(run.name, file_name)
            pending.append((target, fig, count))
    if args.notebooks:
        for target, fig, count in notebook_figures(ROOT / "notebooks"):
            assert_layout(fig)
            pending.append((target, fig, count))

    for target, fig, count in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        save_figure_pdf(fig, target)
        plt.close(fig)
        shown = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
        print(f"Updated: {shown} ({count} estimations)")


if __name__ == "__main__":
    main()
