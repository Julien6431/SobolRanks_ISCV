import itertools

import numpy as np
from scipy.special import binom

from ..multiple_expectations_algorithms import (
    closed_csobol_ISCV_ranks,
    learn_parameters,
)
from .base import BaseEstimator, Method
from .shap_utils import csobol_PF, csobol_PF_gd


def powerset(iterable):
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


def _shapley_from_closed(dim, var, get_closed_sobol, agg_proc="subsets"):
    closed_Sobol = {}
    shapley = np.zeros(dim)

    if agg_proc == "subsets":
        for u in powerset(range(dim)):
            if len(u) == 0:
                closed_Sobol[u] = 0
            elif len(u) == dim:
                closed_Sobol[u] = var
                for i in range(len(u)):
                    shapley[u[i]] += (
                        1
                        / binom(dim - 1, len(u) - 1)
                        * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                    )
            else:
                closed_Sobol[u] = get_closed_sobol(u)
                if len(u) == 1:
                    shapley[u[0]] += (
                        1
                        / binom(dim - 1, len(u) - 1)
                        * (closed_Sobol[u] - closed_Sobol[()])
                    )
                else:
                    for i in range(len(u)):
                        shapley[u[i]] += (
                            1
                            / binom(dim - 1, len(u) - 1)
                            * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                        )
        return shapley / var / dim

    elif agg_proc == "rand_perm":
        raise NotImplementedError("rand_perm aggregation not yet implemented")


class MCkNN(BaseEstimator):
    supports_from_data = True

    def __init__(self, phi, input_distr, N, method=None, **kwargs):
        raise NotImplementedError(
            "MCkNN is data-based. Use MCkNN.from_data(method, X, Y, Nu=...) instead."
        )

    @classmethod
    def from_data(
        cls,
        method,
        X,
        Y,
        Nu=None,
        standardisation=False,
        agg_proc="subsets",
        marginal_esps=None,
        marginal_stds=None,
        **kwargs,
    ):
        """Build a kNN Shapley estimator from a given sample.

        If ``standardisation`` is True, the kNN searches are performed on
        ``(X - marginal_esps) / marginal_stds``. When the marginal moments are
        not provided, empirical means and standard deviations are used. Passing
        the theoretical moments of the input distribution reproduces the
        pre-processing applied by the IS-CV estimator.
        """
        est = cls.__new__(cls)
        est.method = method if isinstance(method, Method) else Method(**(method or {}))
        if est.method.kind not in est._valid_method_kinds:
            raise ValueError(f"Unknown method kind: {est.method.kind}")
        est.phi = None
        est.input_distr = None
        est.X = np.array(X)
        est.Y = np.array(Y).flatten()
        est.N = est.X.shape[0]
        est.dim = est.X.shape[1]
        est.kwargs = kwargs
        est.Nu = Nu if Nu is not None else est.N
        est.standardisation = standardisation
        est.marginal_esps = marginal_esps
        est.marginal_stds = marginal_stds
        est.agg_proc = agg_proc
        est._fitted = False
        return est.fit()

    def fit(self):
        if self.standardisation:
            marginal_esps = (
                np.mean(self.X, axis=0)
                if self.marginal_esps is None
                else np.asarray(self.marginal_esps, dtype=float)
            )
            marginal_stds = (
                np.std(self.X, axis=0, ddof=1)
                if self.marginal_stds is None
                else np.asarray(self.marginal_stds, dtype=float)
            )
            Z = (self.X - marginal_esps) / marginal_stds
        else:
            Z = self.X

        esp = np.mean(self.Y)
        var = np.var(self.Y, ddof=1)

        def get_closed_sobol(u):
            return csobol_PF_gd(u, Z, self.Y, self.Nu) - esp**2

        self.esp = esp
        self.var = var
        self.get_closed_sobol = get_closed_sobol
        self._fitted = True
        return self

    def get_indices(self):
        self._require_fitted()
        return _shapley_from_closed(
            self.dim, self.var, self.get_closed_sobol, self.agg_proc
        )


class MC(BaseEstimator):
    def __init__(
        self,
        phi,
        input_distr,
        N,
        method=None,
        Nu=1,
        agg_proc="subsets",
        fit=True,
        **kwargs,
    ):
        if method is None:
            method = Method(kind="shapley")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        self.Nu = Nu
        self.agg_proc = agg_proc
        if fit:
            self.fit()

    def fit(self):
        X = self.input_distr.getSample(self.N)
        Y = np.array(self.phi(X)).flatten()
        self.esp = np.mean(Y)
        self.var = np.var(Y, ddof=1)

        def get_closed_sobol(u):
            return csobol_PF(u, self.phi, self.input_distr, self.Nu) - self.esp**2

        self.get_closed_sobol = get_closed_sobol
        self._fitted = True
        return self

    def get_indices(self):
        self._require_fitted()
        return _shapley_from_closed(
            self.dim, self.var, self.get_closed_sobol, self.agg_proc
        )


class ShapleyISCV(BaseEstimator):
    def __init__(
        self, phi, input_distr, N, method=None, agg_proc="subsets", fit=True, **kwargs
    ):
        if method is None:
            method = Method(kind="shapley")
        super().__init__(phi, input_distr, N, method=method, **kwargs)
        self.agg_proc = agg_proc
        if fit:
            self.fit()

    def fit(self):
        if self.agg_proc == "subsets":
            ps = powerset(range(self.dim))
            subsets = list(ps)[1:-1]
        elif self.agg_proc == "rand_perm":
            subsets = None
        else:
            raise ValueError(f"Unknown agg_proc: {self.agg_proc}")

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

        self.esp = hat_I[-2]
        self.esp2 = hat_I[-1]
        self.var = self.esp2 - self.esp**2
        expectations = dict(zip(subsets, hat_I[:-2] - self.esp**2))
        self.get_closed_sobol = lambda u: expectations[u]
        self._fitted = True
        return self

    def get_indices(self):
        self._require_fitted()
        return _shapley_from_closed(
            self.dim, self.var, self.get_closed_sobol, self.agg_proc
        )
