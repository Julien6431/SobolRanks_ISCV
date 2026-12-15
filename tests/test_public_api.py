from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from gsa_iscv.experiments.base import BaseExperiment
from gsa_iscv.methods import (
    MC,
    MCkNN,
    Method,
    Saltelli,
    ShapleyISCV,
    SobolISCV,
    SobolRanks,
)
from gsa_iscv.methods.base import BaseEstimator
from gsa_iscv.multiple_expectations_algorithms.utils import get_indices
from gsa_iscv.numerical_examples import TestCaseLoader as CaseLoader
from gsa_iscv.numerical_examples.reference_indices import (
    REF_VALUES_DIR,
    cantilever_latent_mean_cov,
    make_test_case,
    transform_cantilever_latent,
    use_cantilever_latent_transform,
)


class DummyDistribution:
    def getDimension(self):
        return 2


class DummyCase:
    name = "dummy"
    dim = 2

    def get_phi(self):
        return lambda x: x

    def get_input_distr(self):
        return DummyDistribution()


class DummyEstimator(BaseEstimator):
    def __init__(self, phi, input_distr, N, method=None, fit=True, **kwargs):
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        if fit:
            self.fit()

    def fit(self):
        self._fitted = True
        return self


class DummyDataEstimator:
    supports_from_data = True

    @classmethod
    def from_data(cls, method, X, Y, **kwargs):
        estimator = cls()
        estimator.method = method
        estimator.X = X
        estimator.Y = Y
        estimator._fitted = True
        return estimator


def test_public_api_imports():
    assert Method(kind="sobol_first").kind == "sobol_first"
    assert SobolRanks is not None
    assert Saltelli is not None
    assert SobolISCV is not None
    assert MCkNN is not None
    assert ShapleyISCV is not None


def test_hydra_config_is_packaged():
    assert files("gsa_iscv.conf").joinpath("config.yaml").is_file()
    assert files("gsa_iscv.conf").joinpath("setup", "sobol.yaml").is_file()
    assert (
        files("gsa_iscv.conf").joinpath("experiment", "shapley", "base.yaml").is_file()
    )


def test_test_case_loader_returns_callable_case():
    test_case = CaseLoader.gaussian_linear()

    assert test_case.name == "gaussian_linear"
    assert test_case.dim == 3
    assert test_case.get_input_distr().getDimension() == 3
    assert test_case.get_phi().getInputDimension() == 3


def test_sobol_g_loader_honors_dim_when_a_is_null():
    test_case = CaseLoader(name="sobol_g", a=None, dim=6)

    assert test_case.dim == 6
    assert test_case.get_input_distr().getDimension() == 6
    assert test_case.get_phi().getInputDimension() == 6


def test_sobol_g_loader_prefers_explicit_coefficients():
    test_case = CaseLoader(name="sobol_g", a=[1.0, 2.0, 3.0], dim=6)

    assert test_case.dim == 3
    assert test_case.get_input_distr().getDimension() == 3
    assert test_case.get_phi().getInputDimension() == 3


def test_reference_script_builds_sobol_g_case_from_coefficients():
    test_case = make_test_case("sobol_g", dim=6, a=[1.0, 2.0, 3.0], rho=None)

    assert test_case.dim == 3


def test_reference_values_dir_is_under_numerical_examples():
    expected = "gsa_iscv/numerical_examples/ref_values"

    assert REF_VALUES_DIR.as_posix().endswith(expected)


def test_cantilever_latent_transform_applies_exp_to_lognormal_coordinates():
    z = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    transformed = transform_cantilever_latent(z)

    np.testing.assert_allclose(transformed[:3], np.exp(z[:3]))
    np.testing.assert_allclose(transformed[3:], z[3:])


def test_cantilever_latent_mean_cov_are_independent_gaussian():
    mean, cov = cantilever_latent_mean_cov()

    assert mean.shape == (6,)
    assert cov.shape == (6, 6)
    np.testing.assert_allclose(cov, np.diag(np.diag(cov)))
    assert np.all(np.diag(cov) > 0)


def test_reference_script_transform_auto_only_for_cantilever():
    assert use_cantilever_latent_transform("cantilever_beam", "auto")
    assert not use_cantilever_latent_transform("exp_function", "auto")
    assert not use_cantilever_latent_transform(
        "exp_function", "cantilever_lognormal_latent"
    )


def test_get_indices_rejects_invalid_subset_spec():
    with pytest.raises(ValueError, match="subsets must be"):
        get_indices(np.zeros((4, 2)), subsets="bad")


@pytest.mark.slow
def test_sobol_estimator_fit_lifecycle():
    test_case = CaseLoader.gaussian_linear()
    estimator = SobolRanks(
        test_case.get_phi(), test_case.get_input_distr(), N=16, fit=False
    )

    assert not estimator._fitted
    with pytest.raises(RuntimeError, match="must be fitted"):
        estimator.get_indices()

    assert estimator.fit() is estimator
    assert estimator._fitted
    assert estimator.get_indices().shape == (test_case.dim,)


def test_shapley_estimator_fit_lifecycle():
    test_case = CaseLoader.gaussian_linear()
    estimator = ShapleyISCV(
        test_case.get_phi(), test_case.get_input_distr(), N=16, fit=False
    )

    assert not estimator._fitted
    with pytest.raises(RuntimeError, match="must be fitted"):
        estimator.get_indices()


@pytest.mark.slow
def test_mcknn_from_data_returns_fitted_estimator():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([0.0, 1.0, 1.0, 2.0])

    estimator = MCkNN.from_data(Method(kind="shapley"), X, Y)

    assert estimator._fitted
    assert estimator.N == 4
    assert estimator.dim == 2


def test_experiment_instantiates_function_estimator_with_explicit_fit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    experiment = BaseExperiment([], N=8, n_rep=1, test_case=DummyCase())
    experiment.method = Method(kind="sobol_first")

    estimator = experiment._instantiate_estimator(DummyEstimator)

    assert estimator._fitted


def test_experiment_uses_from_data_when_supported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    experiment = BaseExperiment([], N=8, n_rep=1, test_case=DummyCase())
    experiment.method = Method(kind="sobol_first")
    X = np.zeros((4, 2))
    Y = np.zeros(4)

    estimator = experiment._instantiate_estimator(DummyDataEstimator, X=X, Y=Y)

    assert estimator._fitted
    assert estimator.X is X
    assert estimator.Y is Y


def test_cantilever_beam_corr_has_requested_gaussian_copula():
    test_case = CaseLoader(name="cantilever_beam_corr")
    copula = test_case.get_input_distr().getCopula()
    R = np.array(copula.getShapeMatrix())

    assert test_case.dim == 6
    assert R[3, 4] == pytest.approx(-0.55)
    assert R[5, 3] == pytest.approx(0.45)
    assert R[5, 4] == pytest.approx(0.45)
    np.testing.assert_allclose(R[:3, 3:], 0.0)


def test_cantilever_latent_mean_cov_with_correlation():
    _, cov = cantilever_latent_mean_cov(-0.55, 0.45, 0.45)
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)

    assert corr[3, 4] == pytest.approx(-0.55)
    assert corr[3, 5] == pytest.approx(0.45)
    assert corr[4, 5] == pytest.approx(0.45)
    assert use_cantilever_latent_transform("cantilever_beam_corr", "auto")


def test_mcknn_standardisation_uses_given_marginal_moments():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    Y = X.sum(axis=1)

    estimator = MCkNN.from_data(
        Method(kind="shapley"),
        100 * X + 3,
        Y,
        standardisation=True,
        marginal_esps=np.array([3.0, 3.0]),
        marginal_stds=np.array([100.0, 100.0]),
    )

    assert estimator._fitted
    np.testing.assert_allclose(estimator.marginal_stds, [100.0, 100.0])


def test_fire_spread_latent_matches_the_physical_model():
    from scipy.special import ndtr

    from gsa_iscv.numerical_examples.test_cases_examples import (
        FIRE_SIGMA_MAX,
        FIRE_SIGMA_MIN,
        fire_spread,
        fire_spread_latent_to_inputs,
    )

    phi, input_distr = fire_spread(rho=0)
    latent = CaseLoader(name="fire_spread_latent")
    Z = np.random.default_rng(0).normal(size=(200, 10))
    X = fire_spread_latent_to_inputs(Z)

    # Same marginals (dead fuel moisture apart, truncated at 0) and same output.
    for i in set(range(10)) - {5}:
        cdf = input_distr.getMarginal(i).computeCDF(X[:, [i]].tolist())
        np.testing.assert_allclose(np.array(cdf).ravel(), ndtr(Z[:, i]), atol=1e-10)
    np.testing.assert_allclose(
        np.array(latent.get_phi()(Z)), np.array(phi(X)), rtol=1e-10
    )
    # Even far in the tails, the points stay in the domain.
    far = np.random.default_rng(1).normal(scale=4.0, size=(1000, 10))
    assert np.isfinite(np.array(latent.get_phi()(far))).all()
    # sigma is truncated on both sides, so that the output has finite moments.
    ends = np.zeros((2, 10))
    ends[:, 1] = -40, 40
    np.testing.assert_allclose(
        fire_spread_latent_to_inputs(ends)[:, 1], [FIRE_SIGMA_MIN, FIRE_SIGMA_MAX]
    )
    sigma = input_distr.getMarginal(1).getRange()
    assert sigma.getLowerBound()[0] == pytest.approx(FIRE_SIGMA_MIN)
    assert sigma.getUpperBound()[0] == pytest.approx(FIRE_SIGMA_MAX)


def test_fire_spread_shapley_reference_batches_sum_to_one():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts/compute_fire_spread_references.py"
    spec = importlib.util.spec_from_file_location("fire_references", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    values, error = script.compute("shapley", 200, batches=2)
    assert values.shape == error.shape == (10,)
    assert values.sum() == pytest.approx(1.0)


def test_ablation_estimators_are_registered():
    from gsa_iscv.experiments.shapley_experiment import (
        SHAPLEY_ESTIMATOR_KWARGS,
        SHAPLEY_ESTIMATORS,
    )
    from gsa_iscv.experiments.sobol_experiment import (
        SOBOL_ESTIMATOR_KWARGS,
        SOBOL_ESTIMATORS,
    )

    for name in ("cv_ranks", "is_ranks"):
        assert SOBOL_ESTIMATORS[name] is SobolISCV
    for name in ("cv_knn", "is_knn"):
        assert SHAPLEY_ESTIMATORS[name] is ShapleyISCV
    assert SHAPLEY_ESTIMATORS["mc_knn_std"] is MCkNN
    assert SOBOL_ESTIMATOR_KWARGS["cv_ranks"]["alphas"] == "f_X"
    assert SOBOL_ESTIMATOR_KWARGS["is_ranks"] == {
        "alphas": "g_opt",
        "control_variates": False,
    }
    assert SHAPLEY_ESTIMATOR_KWARGS["is_knn"]["control_variates"] is False


@pytest.mark.slow
@pytest.mark.parametrize(
    "kwargs",
    [{"alphas": "f_X"}, {"alphas": "g_opt", "control_variates": False}],
)
def test_sobol_iscv_ablation_variants_run(kwargs):
    test_case = CaseLoader.gaussian_linear()
    estimator = SobolISCV(
        test_case.get_phi(), test_case.get_input_distr(), N=200, **kwargs
    )

    indices = estimator.get_indices()
    assert indices.shape == (test_case.dim,)
    assert np.all(np.isfinite(indices))


def test_optis_ranks_is_registered():
    from gsa_iscv.experiments.sobol_experiment import SOBOL_ESTIMATORS
    from gsa_iscv.methods import SobolRanksOptIS
    from gsa_iscv.utils.plot_figures import METHODS

    assert SOBOL_ESTIMATORS["optis_ranks"] is SobolRanksOptIS
    assert "optis_ranks" in METHODS


def test_optis_ranks_uses_half_budget_for_pilot_and_rest_per_index():
    import openturns as ot

    from gsa_iscv.methods import SobolRanksOptIS

    case = CaseLoader.gaussian_linear()
    calls = []

    def counted(x):
        calls.append(len(x))
        return case.get_phi()(x)

    phi = ot.PythonFunction(case.dim, 1, func_sample=counted)
    indices = SobolRanksOptIS(phi, case.get_input_distr(), 1200).get_indices()
    assert calls == [600] + [600 // case.dim] * case.dim
    assert indices.shape == (case.dim,)
    assert np.all(np.isfinite(indices))


def test_learn_parameters_rejects_unknown_alpha_strategy():
    from gsa_iscv.multiple_expectations_algorithms import learn_parameters

    test_case = CaseLoader.gaussian_linear()
    with pytest.raises(ValueError, match="Unknown alphas strategy"):
        learn_parameters(
            test_case.get_phi(),
            test_case.get_input_distr(),
            50,
            "first_order",
            alphas="bad",
        )


def test_sobol_g_gaussian_indices_are_consistent():
    from gsa_iscv.numerical_examples.reference_indices import sobol_g_gaussian_indices

    a = [0.0, 1.0, 4.5]
    first = sobol_g_gaussian_indices(a, "first")
    total = sobol_g_gaussian_indices(a, "total")
    shapley = sobol_g_gaussian_indices(a, "shapley")

    assert np.sum(first) < 1
    assert np.all(first <= shapley) and np.all(shapley <= total)
    assert np.sum(shapley) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Unknown index kind"):
        sobol_g_gaussian_indices(a, "bad")


def test_plot_methods_cover_all_experiment_estimators():
    from gsa_iscv.experiments.shapley_experiment import SHAPLEY_ESTIMATORS
    from gsa_iscv.experiments.sobol_experiment import SOBOL_ESTIMATORS
    from gsa_iscv.utils.plot_figures import METHODS

    missing = (set(SHAPLEY_ESTIMATORS) | set(SOBOL_ESTIMATORS)) - set(METHODS)
    assert not missing


def _fake_predictions(estimators, n_rep, n_cols, seed=0):
    rng = np.random.default_rng(seed)
    return {key: rng.normal(0.3, 0.05, (n_rep, n_cols)) for key in estimators}


@pytest.mark.parametrize(
    ("kind", "estimators", "n_cols", "expected"),
    [
        ("sobol_first", ["ranks", "pick_freeze", "iscv_ranks", "cv_ranks", "is_ranks"],
         3, "case_first_order.pdf"),
        ("sobol_total", ["pick_freeze", "iscv_ranks"], 6, "case_sobol_combined.pdf"),
        ("shapley", ["mc_knn", "mc_knn_std", "iscv_knn"], 3, "case_shapley.pdf"),
        ("shapley", ["mc_knn", "mc", "iscv_knn"], 3, "case_shapley_combined.pdf"),
    ],
)
def test_panel_figures_draw_article_style(kind, estimators, n_cols, expected):
    import matplotlib.pyplot as plt

    from gsa_iscv.utils.plot_figures import assert_layout, make_panels, panel_figures

    data = _fake_predictions(estimators, 20, n_cols)
    reference = np.full(3, 0.3)
    panels = make_panels(kind, data, 3, reference, reference if n_cols == 6 else None)

    [(file_name, fig, count)] = panel_figures("case", panels)

    assert file_name == expected
    expected_count = sum(values.size for values in data.values())
    if file_name.endswith("_shapley_combined.pdf"):  # bottom panel: all but MC
        expected_count += sum(v.size for k, v in data.items() if k != "mc")
    assert count == expected_count
    assert_layout(fig)
    plt.close(fig)


def test_reference_vector_is_split_by_kind():
    from gsa_iscv.numerical_examples.reference_indices import (
        load_reference_vector,
        split_reference,
    )

    sobol = load_reference_vector("sobol_g_theoretical_dim3.npz", "sobol_first")
    first, total = split_reference(sobol, "sobol_first", 3)
    shapley, none = split_reference(
        load_reference_vector("sobol_g_theoretical_dim3.npz", "shapley"), "shapley", 3
    )

    assert np.all(first < shapley) and np.all(shapley < total)
    assert none is None
    with pytest.raises(ValueError, match="Reference of length"):
        split_reference(sobol, "sobol_first", 4)


def test_experiment_saves_figure_with_reference_file(tmp_path, monkeypatch):
    from gsa_iscv.experiments import SobolExperiment

    monkeypatch.chdir(tmp_path)
    experiment = SobolExperiment(
        ["pick_freeze", "iscv_ranks"], N=8, n_rep=2,
        test_case=CaseLoader(name="sobol_g", dim=3),
        reference_file="sobol_g_theoretical_dim3.npz",
    )
    for key, values in _fake_predictions(experiment.estimators, 10, 3).items():
        np.save(tmp_path / "predictions" / f"{key}.npy", values)

    experiment.save_fig()

    assert (tmp_path / "figures" / "sobol_g_first_order.pdf").stat().st_size > 0
    assert np.load(tmp_path / "predictions" / "ref_values.npy").shape == (6,)


def test_gaussian_copula_correlation_supports_independent_and_normal_copulas():
    import openturns as ot

    from gsa_iscv.methods.shap_utils import gaussian_copula_correlation

    independent = CaseLoader(name="cantilever_beam").get_input_distr()
    correlated = CaseLoader(name="cantilever_beam_corr").get_input_distr()

    np.testing.assert_allclose(gaussian_copula_correlation(independent), np.eye(6))
    assert gaussian_copula_correlation(correlated)[3, 4] == pytest.approx(-0.55)
    with pytest.raises(NotImplementedError, match="Gaussian copula"):
        gaussian_copula_correlation(ot.ComposedDistribution([ot.Uniform()] * 2, ot.ClaytonCopula(2.0)))


@pytest.mark.slow
def test_mc_shapley_on_additive_model_with_lognormal_input():
    import openturns as ot

    np.random.seed(0)
    ot.RandomGenerator.SetSeed(0)
    # Var(X1) = 1 and Var(2 X2) = 4 with independent inputs: Sh = (0.2, 0.8).
    mu, sigma, _ = ot.LogNormalMuSigma(1.0, 1.0).evaluate()
    input_distr = ot.ComposedDistribution([ot.LogNormal(mu, sigma), ot.Normal()])
    phi = ot.SymbolicFunction(["x1", "x2"], ["x1 + 2 * x2"])

    shapley = MC(phi, input_distr, 20000, Nu=5000).get_indices()

    np.testing.assert_allclose(shapley, [0.2, 0.8], atol=0.05)


def test_run_panels_merges_predictions_of_other_runs(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "figures"))
    import generate_run_figures as gen

    def make_run(name, estimators, case="sobol_g"):
        run = tmp_path / name
        (run / ".hydra").mkdir(parents=True)
        (run / "predictions").mkdir()
        estimators_yaml = "\n".join(f"    - {key}" for key in estimators)
        (run / ".hydra" / "config.yaml").write_text(
            "setup:\n  _target_: gsa_iscv.experiments.sobol_experiment.SobolExperiment\n"
            f"  estimators:\n{estimators_yaml}\n  method:\n    kind: sobol_first\n"
            f"test_case:\n  name: {case}\n"
        )
        for key, values in _fake_predictions(estimators, 6, 3).items():
            np.save(run / "predictions" / f"{key}.npy", values)
        return run

    new = make_run("new", ["cv_ranks", "is_ranks"])
    old = make_run("old", ["ranks", "is_ranks"])
    other = make_run("other", ["ranks"], case="cantilever_beam")

    name, panels = gen.run_panels(new, merge=[old])

    assert name == "sobol_g"
    assert set(panels["first"]) == {"cv_ranks", "is_ranks", "ranks"}
    with pytest.raises(ValueError, match="not the same experiment"):
        gen.run_panels(new, merge=[other])


def test_control_variate_fit_is_the_least_squares_solution():
    from gsa_iscv.multiple_expectations_algorithms.csobol_iscv_rank import (
        control_variate_fit,
    )

    rng = np.random.default_rng(0)
    controls = np.column_stack([rng.gamma(2.0, 0.5, 500), np.ones(500)])
    values = np.column_stack([3 * controls[:, 0] + rng.normal(size=500)] * 2)
    estimates, betas = control_variate_fit(values, controls)

    design = np.column_stack([np.ones(500), controls[:, 0] - 1])
    expected = np.linalg.lstsq(design, values[:, 0], rcond=None)[0]
    np.testing.assert_allclose([estimates[0], betas[0]], expected)
    # A constant control brings nothing: plain mean.
    assert betas[1] == 0
    assert estimates[1] == pytest.approx(values[:, 1].mean())


def test_control_variate_solvers_agree():
    from gsa_iscv.multiple_expectations_algorithms.csobol_iscv_rank import (
        control_variate_fit,
    )

    rng = np.random.default_rng(1)
    controls = rng.gamma(2.0, 0.5, (400, 3))
    values = 2 * controls + rng.normal(size=(400, 3))
    exact = control_variate_fit(values, controls)
    optim = control_variate_fit(values, controls, solver="optimisation")

    np.testing.assert_allclose(optim, exact, rtol=1e-4)
    with pytest.raises(ValueError, match="cv_solver"):
        control_variate_fit(values, controls, solver="bfgs")
