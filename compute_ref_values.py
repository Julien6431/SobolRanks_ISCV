import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))

from gsa_iscv.numerical_examples.test_case_module import TestCaseLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute and save Sobol reference values for a test case."
    )
    parser.add_argument(
        "--test-case",
        default="cantilever_beam",
        help="Test case name: cantilever_beam, gaussian_linear, sobol_g, fire_spread",
    )
    parser.add_argument(
        "--method",
        choices=["ranks", "PF"],
        default="ranks",
        help="Reference computation method. Use 'ranks' or 'PF'.",
    )
    parser.add_argument(
        "--N",
        type=int,
        default=1000000,
        help="Number of samples used for reference value computation.",
    )
    parser.add_argument(
        "--compute-exp",
        action="store_true",
        help="Compute additional expectations when method='ranks'.",
    )
    parser.add_argument(
        "--a",
        type=str,
        default=None,
        help="Comma-separated Sobol-g coefficients for sobol_g test case.",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=None,
        help="Dimension for sobol_g test case when --a is not provided.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=None,
        help="Correlation parameter for fire_spread test case.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save reference values to disk.",
    )
    return parser.parse_args()


def parse_coefficients(a_string: str | None) -> list[float] | None:
    if a_string is None:
        return None
    return [float(x.strip()) for x in a_string.split(",") if x.strip()]


def main() -> int:
    args = parse_args()

    kwargs = {}
    if args.test_case == "sobol_g":
        a = parse_coefficients(args.a)
        if a is not None:
            kwargs["a"] = a
        elif args.dim is not None:
            kwargs["dim"] = args.dim
    elif args.test_case == "fire_spread" and args.rho is not None:
        kwargs["rho"] = args.rho

    test_case = TestCaseLoader(name=args.test_case, **kwargs)
    test_case.compute_reference_values(
        N=args.N,
        method=args.method,
        compute_exp=args.compute_exp,
        save=not args.no_save,
    )

    ref_path = test_case._ref_values_path(args.N)
    print(
        f"Reference values computed for '{args.test_case}' using method '{args.method}' and N={args.N}."
    )
    if args.no_save:
        print("Reference values were not saved to disk.")
    else:
        print(f"Saved to: {ref_path}")
        print("Stored fields: values, N, method, test_case")

    if test_case._reference_values is not None:
        print(f"Reference array shape: {test_case._reference_values.shape}")
    if test_case._reference_metadata:
        print("Stored extra metadata:")
        for key, value in test_case._reference_metadata.items():
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
