import math
from pathlib import Path

import numpy as np
import openturns as ot

from gsa_iscv.methods import MC, Method, Saltelli
from gsa_iscv.numerical_examples.test_case_module import TestCaseLoader
from gsa_iscv.numerical_examples.test_cases_examples import (
    cantilever_beam_correlation,
)

CANTILEVER_CASES = ("cantilever_beam", "cantilever_beam_corr")

REF_VALUES_DIR = Path(__file__).resolve().parent / "ref_values"
TARGETS = ("sobol_first", "sobol_total", "shapley", "all")


def load_reference_vector(path, kind):
    """Reference indices stored in an .npz file of ``REF_VALUES_DIR``.

    ``path`` may be a file name inside ``REF_VALUES_DIR``. For Sobol kinds the
    joint first+total vector is preferred when the file holds it.
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REF_VALUES_DIR / path
    if kind == "shapley":
        keys = ("shapley_values",)
    else:
        keys = ("sobol_total_values", "sobol_first_values")
    with np.load(path) as archive:
        key = next((key for key in keys if key in archive), "values")
        return np.asarray(archive[key], dtype=float)


def split_reference(values, kind, dim):
    """Return ``(first-order or Shapley reference, total-order reference)``."""
    values = np.asarray(values, dtype=float)
    if kind != "shapley" and len(values) == 2 * dim:
        return values[:dim], values[dim:]
    if len(values) != dim:
        raise ValueError(f"Reference of length {len(values)} for dimension {dim}")
    return values, None


def parse_coefficients(a_string: str | None) -> list[float] | None:
    if a_string is None:
        return None
    return [float(x.strip()) for x in a_string.split(",") if x.strip()]


def seed_everything(seed: int):
    np.random.seed(seed)
    ot.RandomGenerator.SetSeed(seed)


def make_test_case(
    name: str, dim=None, a=None, rho=None, cantilever_rhos=None
) -> TestCaseLoader:
    kwargs = {}
    if name == "sobol_g":
        if a is not None:
            kwargs["a"] = a
        elif dim is not None:
            kwargs["dim"] = dim
    elif name in {"exp_function", "genz"} and dim is not None:
        kwargs["dim"] = dim
    elif name == "fire_spread" and rho is not None:
        kwargs["rho"] = rho
    elif name == "cantilever_beam_corr" and cantilever_rhos is not None:
        kwargs.update(cantilever_rhos)
    return TestCaseLoader(name=name, **kwargs)


def sobol_g_gaussian_indices(coefficients, kind):
    """Analytical indices of the Sobol-G function with i.i.d. N(0, 1) inputs.

    ``kind`` is ``"first"``, ``"total"`` or ``"shapley"``.
    """
    a = np.asarray(coefficients, dtype=float)
    mean = (
        4 * math.sqrt(2 / math.pi) * math.exp(-1 / 8)
        + 2 * math.erf(1 / (2 * math.sqrt(2)))
    )
    ratios = (20 - mean**2) / (mean + a) ** 2
    variance = np.prod(1 + ratios) - 1
    if kind == "first":
        return ratios / variance
    if kind == "total":
        return np.array([
            ratio * np.prod(np.delete(1 + ratios, i)) / variance
            for i, ratio in enumerate(ratios)
        ])
    if kind == "shapley":
        return np.array([
            sum(
                np.prod([ratios[j] for j in range(len(a)) if mask & (1 << j)])
                / mask.bit_count()
                for mask in range(1, 1 << len(a)) if mask & (1 << i)
            ) / variance
            for i in range(len(a))
        ])
    raise ValueError(f"Unknown index kind: {kind}")


def cantilever_latent_mean_cov(rho_lx_ly=0.0, rho_L_lx=0.0, rho_L_ly=0.0):
    """Mean and covariance of the Gaussian latent vector of the cantilever beam.

    FX, FY and E are lognormal (exp of the latent coordinates) and independent
    of (w, t, L), which are Gaussian and possibly correlated through a Gaussian
    copula: the latent vector is then exactly Gaussian.
    """
    mu_fx, sigma_fx, _ = ot.LogNormalMuSigmaOverMu(556.8, 0.08).evaluate()
    mu_fy, sigma_fy, _ = ot.LogNormalMuSigmaOverMu(453.6, 0.08).evaluate()
    mu_e, sigma_e, _ = ot.LogNormalMuSigmaOverMu(200, 0.06).evaluate()

    mean = np.array([mu_fx, mu_fy, mu_e, 0.062, 0.0987, 4.29])
    std = np.array([sigma_fx, sigma_fy, sigma_e, 0.1 * 0.062, 0.1 * 0.0987, 0.1 * 4.29])
    corr = np.array(cantilever_beam_correlation(rho_lx_ly, rho_L_lx, rho_L_ly))
    cov = np.outer(std, std) * corr
    return mean, cov


def transform_cantilever_latent(z):
    z = np.asarray(z)
    return np.array([np.exp(z[0]), np.exp(z[1]), np.exp(z[2]), z[3], z[4], z[5]])


def make_cantilever_latent_case(cantilever_rhos=None) -> TestCaseLoader:
    physical_case = TestCaseLoader(name="cantilever_beam")
    physical_phi = physical_case.get_phi()
    mean, cov = cantilever_latent_mean_cov(**(cantilever_rhos or {}))

    def latent_phi(z):
        return list(physical_phi(transform_cantilever_latent(z)))

    input_distr = ot.Normal(ot.Point(mean), ot.CovarianceMatrix(cov))
    phi = ot.PythonFunction(6, 1, latent_phi)
    return TestCaseLoader.custom(phi, input_distr, name="cantilever_beam_latent")


def use_cantilever_latent_transform(test_case_name: str, transform: str) -> bool:
    if test_case_name not in CANTILEVER_CASES:
        return False
    return transform in {"auto", "cantilever_lognormal_latent"}


def compute_sobol(test_case: TestCaseLoader, target: str, N: int):
    if target == "sobol_first":
        method = Method(kind="sobol_first")
        values = Saltelli(
            test_case.get_phi(), test_case.get_input_distr(), N, method
        ).get_indices()
        columns = [f"S{i}" for i in range(1, test_case.dim + 1)]
    elif target == "sobol_total":
        method = Method(kind="sobol_total")
        values = Saltelli(
            test_case.get_phi(), test_case.get_input_distr(), N, method
        ).get_indices()
        columns = [f"S{i}" for i in range(1, test_case.dim + 1)] + [
            f"ST{i}" for i in range(1, test_case.dim + 1)
        ]
    else:
        raise ValueError(f"Unknown Sobol target: {target}")
    return np.asarray(values), np.asarray(columns)


def compute_shapley(test_case: TestCaseLoader, N: int, Nu: int | None):
    Nu = N if Nu is None else Nu
    estimator = MC(
        test_case.get_phi(),
        test_case.get_input_distr(),
        N,
        method=Method(kind="shapley"),
        Nu=Nu,
    )
    values = estimator.get_indices()
    columns = np.asarray([f"Sh{i}" for i in range(1, test_case.dim + 1)])
    return np.asarray(values), columns


def build_output_path(
    output_dir: Path,
    test_case_name: str,
    target: str,
    N: int,
    seed: int,
    transform: str,
):
    safe_transform = transform.replace("_", "-")
    return (
        output_dir / f"{test_case_name}_{target}_N{N}_seed{seed}_{safe_transform}.npz"
    )


def save_results(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def compute_reference_indices(
    test_case_name: str,
    target: str,
    N: int,
    Nu: int | None = None,
    seed: int = 42,
    dim: int | None = None,
    a: list[float] | None = None,
    rho: float | None = None,
    transform: str = "auto",
    cantilever_rhos: dict | None = None,
):
    if N <= 0:
        raise ValueError("N must be positive")
    if Nu is not None and Nu <= 0:
        raise ValueError("Nu must be positive")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if (
        transform == "cantilever_lognormal_latent"
        and test_case_name not in CANTILEVER_CASES
    ):
        raise ValueError(
            "cantilever_lognormal_latent can only be used with cantilever_beam"
        )

    seed_everything(seed)
    test_case = make_test_case(
        test_case_name, dim=dim, a=a, rho=rho, cantilever_rhos=cantilever_rhos
    )
    case_rhos = (
        {k: test_case.metadata[k] for k in ("rho_lx_ly", "rho_L_lx", "rho_L_ly")}
        if test_case_name == "cantilever_beam_corr"
        else None
    )
    shapley_case = (
        make_cantilever_latent_case(case_rhos)
        if use_cantilever_latent_transform(test_case_name, transform)
        else test_case
    )

    results = {
        "test_case": np.asarray(test_case_name),
        "target": np.asarray(target),
        "N": np.asarray(N),
        "Nu": np.asarray(N if Nu is None else Nu),
        "seed": np.asarray(seed),
        "dim": np.asarray(test_case.dim),
        "transform": np.asarray(transform),
    }
    if case_rhos is not None:
        results.update({k: np.asarray(v) for k, v in case_rhos.items()})

    if target in {"sobol_first", "all"}:
        values, columns = compute_sobol(test_case, "sobol_first", N)
        results["sobol_first_values"] = values
        results["sobol_first_columns"] = columns
        if target == "sobol_first":
            results["values"] = values
            results["columns"] = columns

    if target in {"sobol_total", "all"}:
        values, columns = compute_sobol(test_case, "sobol_total", N)
        results["sobol_total_values"] = values
        results["sobol_total_columns"] = columns
        if target == "sobol_total":
            results["values"] = values
            results["columns"] = columns

    if target in {"shapley", "all"}:
        values, columns = compute_shapley(shapley_case, N, Nu)
        results["shapley_values"] = values
        results["shapley_columns"] = columns
        if target == "shapley":
            results["values"] = values
            results["columns"] = columns
        if shapley_case.name == "cantilever_beam_latent":
            mean, cov = cantilever_latent_mean_cov(**(case_rhos or {}))
            results["latent_mean"] = mean
            results["latent_cov"] = cov

    return results
