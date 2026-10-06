import numpy as np
import openturns as ot
import openturns.experimental as otexp

from ..multiple_expectations_algorithms import (
    closed_csobol_ISCV_ranks,
    learn_parameters,
)
from .base import BaseEstimator, Method


class SobolRanks(BaseEstimator):
    supports_from_data = True

    def __init__(self, phi, input_distr, N, method=None, fit=True, **kwargs):
        if method is None:
            method = Method(kind="sobol_first")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        if fit:
            self.fit()

    @classmethod
    def from_data(cls, method, X, Y, **kwargs):
        est = cls.__new__(cls)
        est.method = method if isinstance(method, Method) else Method(**(method or {}))
        if est.method.kind not in est._valid_method_kinds:
            raise ValueError(f"Unknown method kind: {est.method.kind}")
        est.phi = None
        est.input_distr = None
        est.X = X
        est.Y = Y
        est.N = X.getSize()
        est.dim = X.getDimension()
        est.kwargs = kwargs
        est._fitted = False
        return est.fit()

    def fit(self):
        if not hasattr(self, "X") or not hasattr(self, "Y"):
            X = self.input_distr.getSample(self.N)
            Y = self.phi(X)
            self.X = X
            self.Y = Y
        else:
            X = self.X
            Y = self.Y
        self.mySobol = otexp.RankSobolSensitivityAlgorithm(X, Y)
        self._fitted = True
        return self

    def get_indices(self):
        self._require_fitted()
        if self.method.kind == "sobol_total":
            raise NotImplementedError(
                "RankSobolSensitivityAlgorithm (SobolRanks) does not support "
                "total-order indices in this version of OpenTURNS. "
                "Use Saltelli (function-based) with method.kind='sobol_total' instead."
            )
        return np.array(self.mySobol.getFirstOrderIndices())

    def get_otSobol(self):
        self._require_fitted()
        return self.mySobol


class Saltelli(BaseEstimator):
    def __init__(self, phi, input_distr, N, method=None, fit=True, **kwargs):
        if method is None:
            method = Method(kind="sobol_first")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        if fit:
            self.fit()

    def fit(self):
        inputDesign = ot.SobolIndicesExperiment(self.input_distr, self.N).generate()
        outputDesign = self.phi(inputDesign)
        self.mySobol = ot.SaltelliSensitivityAlgorithm(
            inputDesign, outputDesign, self.N
        )
        self._fitted = True
        return self

    def get_indices(self):
        self._require_fitted()
        S_first = np.array(self.mySobol.getFirstOrderIndices())
        if self.method.kind == "sobol_total":
            S_total = np.array(self.mySobol.getTotalOrderIndices())
            return np.concatenate([S_first, S_total])
        return S_first

    def get_first_and_total_order(self):
        self._require_fitted()
        return (
            np.array(self.mySobol.getFirstOrderIndices()),
            np.array(self.mySobol.getTotalOrderIndices()),
        )

    def get_otSobol(self):
        self._require_fitted()
        return self.mySobol


class SobolISCV(BaseEstimator):
    def __init__(self, phi, input_distr, N, method=None, fit=True, **kwargs):
        if method is None:
            method = Method(kind="sobol_first")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        if fit:
            self.fit()

    def _resolve_subsets(self):

        subsets = self.method.subsets
        if subsets is None:
            if self.method.kind == "sobol_first":
                subsets = "first_order"
                self.subsets_name = "first_order"
            elif self.method.kind == "sobol_total":
                subsets = [[i] for i in range(self.dim)] + [
                    [x for x in range(self.dim) if x != i] for i in range(self.dim)
                ]
                self.subsets_name = "total_order"
        elif isinstance(subsets, str):
            self.subsets_name = subsets
        elif isinstance(subsets, list):
            self.subsets_name = "custom"
        else:
            raise RuntimeError("'subsets' must be a string or a list")
        return subsets

    def fit(self):
        subsets = self._resolve_subsets()

        (
            g_thetas,
            g_alpha_star,
            beta_stars,
            self.new_input_distr,
            marginal_esps,
            marginal_stds,
        ) = learn_parameters(self.phi, self.input_distr, self.N, subsets, **self.kwargs)

        hat_I, _ = closed_csobol_ISCV_ranks(
            self.phi,
            self.new_input_distr,
            self.N,
            g_thetas,
            g_alpha_star,
            beta_stars,
            subsets,
            marginal_esps=marginal_esps,
            marginal_stds=marginal_stds,
            **self.kwargs,
        )

        self.expectations = hat_I
        self.subsets = subsets
        self._fitted = True
        return self

    def get_indices(self):
        self._require_fitted()
        esp_phi = self.expectations[-2]
        var_phi = self.expectations[-1] - esp_phi**2
        if self.subsets_name == "total_order":
            sob_indices = (self.expectations[:-2] - esp_phi**2) / var_phi
            sob_indices[self.dim :] = 1 - sob_indices[self.dim :]
            return sob_indices
        else:
            return (self.expectations[:-2] - esp_phi**2) / var_phi
