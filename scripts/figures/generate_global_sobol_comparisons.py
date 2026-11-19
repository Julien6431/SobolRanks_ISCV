"""Create one first-only versus joint Sobol figure for each article model.

The figures are written to logs/global_figures/ and checked (shared y scale,
legend alignment, embedded Fontin Sans fonts) before anything is replaced.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from generate_run_figures import ROOT, run_panels
from omegaconf import OmegaConf

from gsa_iscv.numerical_examples.reference_indices import REF_VALUES_DIR
from gsa_iscv.utils.figure_style import configure_figure_style
from gsa_iscv.utils.plot_figures import (
    FONT_SCALE,
    REFERENCE_KEY,
    TEMPLATES,
    assert_layout,
    figure_pdf_bytes,
    ghostscript_executable,
    method_handles,
    reference_handle,
    render,
    verify_legend_alignment,
)

TOOLS = Path(__file__).resolve().parent
OUTPUT = ROOT / "logs/global_figures"
TEN_DIM_HEIGHT = 6.5
LEGEND_FONTSIZE = 21.6
RUN_PAIRS = (
    ("cantilever_beam", "cantilever_beam_sobol_2026-10-08_07-34-48",
     "cantilever_beam_sobol_2026-10-07_07-25-33"),
    ("exp_function", "exp_function_sobol_2026-10-08_07-37-36",
     "exp_function_sobol_2026-10-07_07-54-59"),
    ("sobol_g", "sobol_g_sobol_2026-10-08_12-24-37",
     "sobol_g_sobol_2026-10-08_12-28-13"),
)


def load_pair(model, first_name, joint_name, extra_first=()):
    """``extra_first``: run names whose first-order estimators are added to the
    first-order panel (same model and N)."""
    first_run, joint_run = (ROOT / "logs" / name for name in (first_name, joint_name))
    first_cfg = OmegaConf.load(first_run / ".hydra/config.yaml")
    joint_cfg = OmegaConf.load(joint_run / ".hydra/config.yaml")
    assert first_cfg.test_case.name == joint_cfg.test_case.name == model
    assert first_cfg.N == joint_cfg.N
    first = run_panels(first_run)[1]["first"]
    for name in extra_first:
        extra_run = ROOT / "logs" / name
        extra_cfg = OmegaConf.load(extra_run / ".hydra/config.yaml")
        assert extra_cfg.test_case.name == model and extra_cfg.N == first_cfg.N
        if model == "sobol_g":
            np.testing.assert_array_equal(extra_cfg.test_case.a, first_cfg.test_case.a)
        for key, values in run_panels(extra_run)[1]["first"].items():
            if key == REFERENCE_KEY:
                np.testing.assert_allclose(values, first[REFERENCE_KEY], atol=1e-12)
            else:
                assert key not in first, f"{key} already in {first_name}"
                first[key] = values
    joint_panels = run_panels(joint_run)[1]
    joint_first, joint_total = joint_panels["first"], joint_panels["total"]
    estimators = [key for key in first if key != REFERENCE_KEY]
    dimensions = first[estimators[0]].shape[1]
    assert dimensions == next(v.shape[1] for k, v in joint_first.items() if k != REFERENCE_KEY)
    if model == "sobol_g":
        np.testing.assert_array_equal(first_cfg.test_case.a, joint_cfg.test_case.a)
    joint = {}
    for key in joint_first:
        axis = 0 if key == REFERENCE_KEY else 1
        joint[key] = np.concatenate((joint_first[key], joint_total[key]), axis=axis)
        if key != REFERENCE_KEY:
            np.testing.assert_array_equal(
                joint[key], np.load(joint_run / "predictions" / f"{key}.npy")
            )
    labels = [TEMPLATES["first"].format(i=i) for i in range(1, dimensions + 1)]
    joint_labels = labels + [TEMPLATES["total"].format(i=i) for i in range(1, dimensions + 1)]
    return first, joint, dimensions, labels, joint_labels


def draw_comparison(first, joint, dimensions, labels, joint_labels):
    font_scale = FONT_SCALE
    legend_fontsize = LEGEND_FONTSIZE
    fig, axes = plt.subplots(
        1, 2, figsize=(16, TEN_DIM_HEIGHT if dimensions >= 10 else 6.3), sharey=True,
        gridspec_kw={"width_ratios": [1, 2]},
    )
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.12, top=0.90, wspace=0.08)
    _, first_count = render(first, TEMPLATES["first"], ax=axes[0],
                            show_legend=False, xlabels=labels,
                            ylabel="Sobol index", font_scale=font_scale)
    _, joint_count = render(joint, TEMPLATES["first"], ax=axes[1],
                            show_legend=False, xlabels=joint_labels,
                            ylabel="Sobol index", font_scale=font_scale)
    # A single horizontal y label and legend describe the entire figure.
    axes[1].set_ylabel("")
    axes[1].axvline(dimensions + 0.5, color="#D4DBE3", linewidth=0.9,
                    linestyle=(0, (3, 4)), zorder=0)
    values = np.concatenate([array.ravel() for data in (first, joint) for array in data.values()])
    margin = np.ptp(values) * 0.09
    axes[0].set_ylim(values.min() - margin, values.max() + margin)
    handles = method_handles(set(first) | set(joint))
    if REFERENCE_KEY in first or REFERENCE_KEY in joint:
        handles.append(reference_handle())
    fig.canvas.draw()
    label = axes[0].yaxis.label
    baseline = label.get_transform().transform(label.get_position())[1]
    header_y = baseline / fig.bbox.height
    legend = axes[0].legend(
        handles=handles, loc="center right", bbox_to_anchor=(0.995, header_y),
        bbox_transform=fig.transFigure, ncols=len(handles), frameon=False,
        fontsize=legend_fontsize, borderaxespad=0, borderpad=0,
        handlelength=1.4, columnspacing=1.0,
    )
    fig.canvas.draw()
    text = legend.get_texts()[0]
    legend_baseline = text.get_transform().transform(text.get_position())[1]
    header_y += (baseline - legend_baseline) / fig.bbox.height
    legend.set_bbox_to_anchor((0.995, header_y), transform=fig.transFigure)
    fig.canvas.draw()
    verify_legend_alignment(axes[0])
    assert_layout(fig, font_scale=font_scale, legend_fontsize=legend_fontsize)
    assert all(text.get_fontsize() == 24 for ax in axes for text in ax.get_xticklabels())
    assert len(fig.axes) == 2 and sum(ax.get_legend() is not None for ax in axes) == 1
    np.testing.assert_array_equal(axes[0].get_ylim(), axes[1].get_ylim())
    np.testing.assert_allclose(axes[1].get_position().width / axes[0].get_position().width, 2)
    np.testing.assert_allclose(axes[0].get_position().height, axes[1].get_position().height)
    assert [text.get_text() for text in axes[0].get_xticklabels()] == labels
    assert [text.get_text() for text in axes[1].get_xticklabels()] == joint_labels
    assert len(axes[0].collections) == dimensions * (len(first) - 1) + 1
    return fig, first_count, joint_count


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[model for model, _, _ in RUN_PAIRS],
                        help="Regenerate only one model's global figure")
    parser.add_argument(
        "--add-first", nargs="+", default=[], metavar="RUN",
        help="Runs (names in logs/) whose first-order estimators are added to the "
             "first-order panel of their model; requires --suffix",
    )
    parser.add_argument(
        "--suffix",
        help="Write <model>_sobol_comparison_<suffix>.pdf, next to the existing figures",
    )
    args = parser.parse_args()
    if ghostscript_executable() is None:
        parser.error("Ghostscript (rungs, gswin64c or gs) is required for tight cropping")
    if bool(args.add_first) != bool(args.suffix):
        parser.error("--add-first and --suffix go together")
    extra = {}
    for name in args.add_first:
        model = OmegaConf.load(ROOT / "logs" / name / ".hydra/config.yaml").test_case.name
        extra.setdefault(model, []).append(name)
    selected = [
        pair for pair in RUN_PAIRS
        if (args.model is None or pair[0] == args.model) and (not extra or pair[0] in extra)
    ]
    stem = "_sobol_comparison" + (f"_{args.suffix}" if args.suffix else "")
    targets = {OUTPUT / f"{model}{stem}.pdf" for model, _, _ in selected}
    originals = {path: digest(path) for path in targets if path.is_file()}
    protected = {
        path: digest(path)
        for folder in (ROOT / "logs", ROOT / "notebooks", REF_VALUES_DIR)
        for path in folder.rglob("*")
        if path.is_file() and path not in targets
        and path.suffix.lower() in {".pdf", ".png", ".svg", ".npy", ".npz", ".csv", ".yaml"}
    }
    configure_figure_style()
    pending = []
    for model, first_run, joint_run in selected:
        data = load_pair(model, first_run, joint_run, extra.get(model, ()))
        fig, first_count, joint_count = draw_comparison(*data)
        content = figure_pdf_bytes(fig)
        plt.close(fig)
        target = OUTPUT / f"{model}{stem}.pdf"
        font_scale = FONT_SCALE
        extra_runs = {"extra_first_runs": extra[model]} if model in extra else {}
        pending.append((target, content, {
            "model": model, "first_only_run": first_run, "joint_run": joint_run,
            **extra_runs,
            "dimensions": data[2], "observations": {"first_only": first_count, "joint": joint_count},
            "font_sizes_pt": {"ylabel": 15 * font_scale, "xticks": 18 * font_scale,
                              "yticks": 13 * font_scale,
                              "legend": LEGEND_FONTSIZE},
            "canvas_size_inches": [16, TEN_DIM_HEIGHT if data[2] >= 10 else 6.3],
        }))
        print(f"Prepared global figure: {model}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    for path, previous in originals.items():
        assert digest(path) == previous, f"Figure changed during preparation: {path}"
    report_path = TOOLS / "global_sobol_comparisons.json"
    prior = json.loads(report_path.read_text())["figures"] if report_path.exists() else []
    written = {str(target.relative_to(ROOT)) for target, _, _ in pending}
    report = [entry for entry in prior if entry["pdf"] not in written]
    for target, content, metadata in pending:
        with target.open("wb") as stream:
            stream.write(content)
        fonts = subprocess.run(["pdffonts", str(target)], capture_output=True, text=True, check=True)
        rows = fonts.stdout.splitlines()[2:]
        assert not fonts.stderr and rows and all("FontinSans-" in row and "yes yes" in row for row in rows)
        report.append({**metadata, "pdf": str(target.relative_to(ROOT)), "sha256": digest(target)})
    for path, previous in protected.items():
        assert digest(path) == previous, f"Existing file changed: {path}"
    report_path.write_text(json.dumps({
        "figures": sorted(report, key=lambda entry: (entry["model"], entry["pdf"])),
        "existing_files_verified_unchanged": len(protected),
    }, indent=2))
    print(f"Updated {len(pending)} tightly cropped global PDF(s) in {OUTPUT}.")
    print(f"Verified common y scales, 1:2 panel widths, shared legends, and {len(protected)} unchanged files.")


if __name__ == "__main__":
    main()
