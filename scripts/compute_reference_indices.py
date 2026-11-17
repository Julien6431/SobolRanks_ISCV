import argparse
from pathlib import Path

from gsa_iscv.numerical_examples.reference_indices import (
    REF_VALUES_DIR,
    TARGETS,
    build_output_path,
    compute_reference_indices,
    parse_coefficients,
    save_results,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and save reference Sobol or Shapley indices."
    )
    parser.add_argument(
        "--test-case",
        default="cantilever_beam",
        help=(
            "Test case name: cantilever_beam, cantilever_beam_corr, sobol_g, "
            "exp_function, genz, fire_spread."
        ),
    )
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default="all",
        help="Target indices to compute.",
    )
    parser.add_argument(
        "--N",
        type=int,
        default=100000,
        help="Sample size used by Saltelli and by the outer Shapley MC estimate.",
    )
    parser.add_argument(
        "--Nu",
        type=int,
        default=None,
        help="Inner conditional sample size for Shapley MC. Defaults to N.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--dim",
        type=int,
        default=None,
        help="Dimension for test cases that support it.",
    )
    parser.add_argument(
        "--a",
        type=str,
        default=None,
        help="Comma-separated Sobol-g coefficients. Overrides --dim.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=None,
        help="Correlation parameter for fire_spread.",
    )
    parser.add_argument(
        "--rho-lx-ly",
        type=float,
        default=None,
        help="cantilever_beam_corr: correlation between w (l_X) and t (l_Y).",
    )
    parser.add_argument(
        "--rho-L-lx",
        type=float,
        default=None,
        help="cantilever_beam_corr: correlation between L and w (l_X).",
    )
    parser.add_argument(
        "--rho-L-ly",
        type=float,
        default=None,
        help="cantilever_beam_corr: correlation between L and t (l_Y).",
    )
    parser.add_argument(
        "--transform",
        choices=("auto", "none", "cantilever_lognormal_latent"),
        default="auto",
        help=(
            "Transformation used for Shapley MC. 'auto' applies the independent "
            "Gaussian latent transformation for cantilever_beam(_corr) only."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REF_VALUES_DIR,
        help="Directory where the .npz file is written.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Compute values but do not save them.",
    )
    return parser.parse_args()


def print_result(name, results):
    values = results[f"{name}_values"]
    columns = results[f"{name}_columns"]
    print(f"{name}:", dict(zip(columns, values)))


def main() -> int:
    args = parse_args()
    cantilever_rhos = {
        key: value
        for key, value in (
            ("rho_lx_ly", args.rho_lx_ly),
            ("rho_L_lx", args.rho_L_lx),
            ("rho_L_ly", args.rho_L_ly),
        )
        if value is not None
    }
    results = compute_reference_indices(
        test_case_name=args.test_case,
        target=args.target,
        N=args.N,
        Nu=args.Nu,
        seed=args.seed,
        dim=args.dim,
        a=parse_coefficients(args.a),
        rho=args.rho,
        transform=args.transform,
        cantilever_rhos=cantilever_rhos or None,
    )

    if args.target in {"sobol_first", "all"}:
        print_result("sobol_first", results)
    if args.target in {"sobol_total", "all"}:
        print_result("sobol_total", results)
    if args.target in {"shapley", "all"}:
        print_result("shapley", results)

    if not args.no_save:
        path = build_output_path(
            args.output_dir,
            args.test_case,
            args.target,
            args.N,
            args.seed,
            args.transform,
        )
        save_results(path, **results)
        print(f"Saved reference indices to: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
