"""Restyle saved experiment PDFs without rerunning estimators.

Historical manual reference updates and the plotting-only exclusion are recorded
below so that regeneration preserves the contents of these figures. Runs absent
from this registry use predictions/ref_values.npy when available.
Multi-panel ``*_combined.pdf`` figures are left untouched.
"""

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from gsa_iscv.numerical_examples.reference_indices import (
    REF_VALUES_DIR,
    sobol_g_gaussian_indices,
)
from gsa_iscv.utils.plot_figures import METHODS, plot_boxplots

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = REF_VALUES_DIR

# These are the reference sources used in the existing manually updated PDFs.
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
    "exp_function_shapley_2026-10-08_07-55-08":
        "exp_function_sobol_first_theoretical_dim6.npz",
}
THEORETICAL_G_RUNS = {
    "sobol_g_sobol_2026-10-08_12-24-37",
    "sobol_g_sobol_2026-10-08_12-28-13",
    "sobol_g_shapley_2026-10-08_12-42-51",
}
PLOTTING_EXCLUSIONS = {
    ("cantilever_beam_sobol_2026-10-08_07-34-48", "iscv_ranks"): [52],
}


def reference_values(run, cfg, kind, dim):
    if run.name in THEORETICAL_G_RUNS:
        return sobol_g_gaussian_indices(cfg.test_case.a, kind)
    if run.name in REFERENCE_FILES:
        with np.load(REF_DIR / REFERENCE_FILES[run.name]) as archive:
            values = archive["values"].copy()
        if kind == "total":
            values = values[dim:]
        else:
            values = values[:dim]
    else:
        path = run / "predictions/ref_values.npy"
        if not path.exists() or kind == "total":
            return None
        values = np.load(path, allow_pickle=False)
    if values.shape != (dim,):
        raise ValueError(f"Reference dimension mismatch in {run}: {values.shape}")
    return values


def figure_data(pdf):
    run = pdf.parent.parent
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    setup = next(cfg[key] for key in ("setup", "pipeline", "experiment") if key in cfg)
    kind = "shapley" if "shapley" in str(setup.get("_target_", "")).lower() else (
        "total" if "total_order" in pdf.stem else "first"
    )
    data = {}
    for estimator in setup.estimators:
        if "no_mc" in pdf.stem and estimator == "mc":
            continue
        path = run / "predictions" / f"{estimator}.npy"
        if not path.exists():
            continue  # Some early runs stopped before all estimators completed.
        values = np.load(path, allow_pickle=False)
        if values.ndim != 2:
            raise ValueError(f"Expected a 2D prediction array: {path}")
        method_kind = setup.get("method", {}).get("kind", "sobol_first")
        joint = method_kind == "sobol_total"
        dim = values.shape[1] // 2 if joint else values.shape[1]
        if kind == "total" and not joint:
            raise ValueError(f"Total-order figure without joint predictions: {pdf}")
        values = values[:, dim:] if kind == "total" else values[:, :dim]
        excluded = PLOTTING_EXCLUSIONS.get((run.name, estimator), [])
        if excluded:
            values = np.delete(values, excluded, axis=0)
        data[estimator] = values
    if not data:
        raise ValueError(f"No predictions found for {pdf}")
    dimensions = {values.shape[1] for values in data.values()}
    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent prediction dimensions for {pdf}")
    dim = dimensions.pop()
    ref = reference_values(run, cfg, kind, dim)
    if ref is not None:
        data["ref_values"] = ref
    template = {
        "first": "$S_{{{i}}}$",
        "total": "$S_{{{i}}}^T$",
        "shapley": "$Sh_{{{i}}}$",
    }[kind]
    return data, METHODS, template


def notebook_jobs(folder):
    """Regenerate the older notebook figures from their saved NPZ archives."""
    keys = {
        "ref_values": "ref_values",
        "sobolPF": "pick_freeze",
        "sobolRanks": "ranks",
        "sobolRanksISCV": "iscv_ranks",
        "sobolRanksMEaISCV": "meaiscv_ranks",
    }
    jobs = []
    for pdf in sorted((folder / "Figures").glob("*.pdf")):
        with np.load(folder / "data" / f"{pdf.stem}.npz") as archive:
            data = {key: archive[source].copy() for source, key in keys.items()}
        jobs.append((pdf, data, METHODS, "$S_{{{i}}}$"))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs-dir", type=Path, default=ROOT / "logs")
    parser.add_argument("--notebooks-dir", type=Path, default=ROOT / "notebooks")
    parser.add_argument("--preview-dir", type=Path, help="Also save PNG layout previews")
    args = parser.parse_args()
    figures = sorted(args.logs_dir.glob("*/figures/*.pdf"))
    # Multi-panel "*_combined.pdf" figures are produced by other tools: this
    # script can only redraw single-panel figures and must not overwrite them.
    skipped = [pdf for pdf in figures if pdf.stem.endswith("_combined")]
    figures = [pdf for pdf in figures if pdf not in skipped]
    for pdf in skipped:
        print(f"Skipped (multi-panel figure): {pdf}")
    # Validate all inputs before overwriting any figure.
    jobs = [(pdf, *figure_data(pdf)) for pdf in figures]
    jobs.extend(notebook_jobs(args.notebooks_dir))
    inputs = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in (args.logs_dir, args.notebooks_dir / "data", REF_DIR)
        for path in folder.rglob("*.np*")
    }
    for pdf, data, methods, template in jobs:
        fig, ax = plot_boxplots(data, methods=methods, xlabel_template=template)
        fig.canvas.draw()
        legend = ax.get_legend()
        bounds = legend.get_window_extent(fig.canvas.get_renderer())
        axes_bounds = ax.get_window_extent()
        if bounds.y0 <= axes_bounds.y1:
            raise ValueError(f"Legend overlaps plotting area: {pdf}")
        if bounds.x0 < axes_bounds.x0 or bounds.x1 > axes_bounds.x1:
            raise ValueError(f"Legend is too wide: {pdf}")
        if "ref_values" in data:
            lines = ax.collections[-1].get_segments()
            np.testing.assert_allclose([line[0, 1] for line in lines], data["ref_values"])
        fig.savefig(pdf, bbox_inches="tight", dpi=700)
        if args.preview_dir:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                args.preview_dir / f"{pdf.parent.parent.name}__{pdf.stem}.png",
                bbox_inches="tight", dpi=100,
            )
        plt.close(fig)
        print(f"Updated: {pdf}")
    for path, digest in inputs.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input file changed: {path}")
    print(f"Updated {len(jobs)} PDFs; legends and reference lines verified.")
    print("Prediction arrays and reference files verified unchanged.")


if __name__ == "__main__":
    main()
