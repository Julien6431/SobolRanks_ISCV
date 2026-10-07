from importlib.resources import files

import numpy as np
import pytest

from gsa_iscv.experiments.base import BaseExperiment
from gsa_iscv.methods import MCkNN, Method, Saltelli, ShapleyISCV, SobolISCV, SobolRanks
from gsa_iscv.methods.base import BaseEstimator
from gsa_iscv.multiple_expectations_algorithms.utils import get_indices
from gsa_iscv.numerical_examples import TestCaseLoader as CaseLoader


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


def test_experiment_instantiates_function_estimator_with_explicit_fit():
    experiment = BaseExperiment([], N=8, n_rep=1, test_case=DummyCase())
    experiment.method = Method(kind="sobol_first")

    estimator = experiment._instantiate_estimator(DummyEstimator)

    assert estimator._fitted


def test_experiment_uses_from_data_when_supported():
    experiment = BaseExperiment([], N=8, n_rep=1, test_case=DummyCase())
    experiment.method = Method(kind="sobol_first")
    X = np.zeros((4, 2))
    Y = np.zeros(4)

    estimator = experiment._instantiate_estimator(DummyDataEstimator, X=X, Y=Y)

    assert estimator._fitted
    assert estimator.X is X
    assert estimator.Y is Y
