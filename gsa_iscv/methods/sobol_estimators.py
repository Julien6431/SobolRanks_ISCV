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

    def __init__(self, phi, input_distr, N, method=None, **kwargs):
        if method is None:
            method = Method(kind="sobol_first")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        X = self.input_distr.getSample(self.N)
        Y = self.phi(X)
        self.mySobol = otexp.RankSobolSensitivityAlgorithm(X, Y)
        self._fitted = True

    @classmethod
    def from_data(cls, method, X, Y, **kwargs):
        est = cls.__new__(cls)
        est.method = method if isinstance(method, Method) else Method(**(method or {}))
        est.X = X
        est.Y = Y
        est.N = X.getSize()
        est.dim = X.getDimension()
        est.kwargs = kwargs
        est.mySobol = otexp.RankSobolSensitivityAlgorithm(X, Y)
        est._fitted = True
        return est

    def get_indices(self):
        if self.method.kind == "sobol_total":
            raise NotImplementedError(
                "RankSobolSensitivityAlgorithm (SobolRanks) does not support "
                "total-order indices in this version of OpenTURNS. "
                "Use Saltelli (function-based) with method.kind='sobol_total' instead."
            )
        return np.array(self.mySobol.getFirstOrderIndices())

    def get_otSobol(self):
        return self.mySobol


class Saltelli(BaseEstimator):
    def __init__(self, phi, input_distr, N, method=None, **kwargs):
        if method is None:
            method = Method(kind="sobol_first")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        inputDesign = ot.SobolIndicesExperiment(self.input_distr, self.N).generate()
        outputDesign = self.phi(inputDesign)
        self.mySobol = ot.SaltelliSensitivityAlgorithm(
            inputDesign, outputDesign, self.N
        )
        self._fitted = True

    def get_indices(self):
        S_first = np.array(self.mySobol.getFirstOrderIndices())
        if self.method.kind == "sobol_total":
            S_total = np.array(self.mySobol.getTotalOrderIndices())
            return np.concatenate([S_first, S_total])
        return S_first

    def get_first_and_total_order(self):
        return (
            np.array(self.mySobol.getFirstOrderIndices()),
            np.array(self.mySobol.getTotalOrderIndices()),
        )

    def get_otSobol(self):
        return self.mySobol


class SobolISCV(BaseEstimator):
    def __init__(self, phi, input_distr, N, method=None, **kwargs):
        if method is None:
            method = Method(kind="sobol_first")
        super().__init__(phi, input_distr, N, method=method, **kwargs)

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

        (
            g_thetas,
            g_alpha_star,
            beta_stars,
            self.new_input_distr,
            marginal_esps,
            marginal_stds,
        ) = learn_parameters(self.phi, self.input_distr, self.N, subsets)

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

    def get_indices(self):
        esp_phi = self.expectations[-2]
        var_phi = self.expectations[-1] - esp_phi**2
        if self.subsets_name == "total_order":
            sob_indices = (self.expectations[:-2] - esp_phi**2) / var_phi
            sob_indices[self.dim :] = 1 - sob_indices[self.dim :]
            return sob_indices
        else:
            return (self.expectations[:-2] - esp_phi**2) / var_phi
