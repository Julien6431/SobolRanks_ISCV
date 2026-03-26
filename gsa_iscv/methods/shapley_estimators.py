from scipy.special import binom
import numpy as np
import itertools


from ..multiple_expectations_algorithms import (
    learn_parameters,
    closed_csobol_ISCV_ranks,
)
from gsa_iscv.methods.shap_utils import csobol_PF_gd, csobol_PF


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


class BaseShapleyEstimator:
    def __init__(self, agg_proc="subsets", **kwargs):
        self.agg_proc = agg_proc
        self.kwargs = kwargs

    def _gen_perms(self):
        self.m = self.kwargs.get("m", 10**3)
        if isinstance(self.m, int):
            self.perm = None
        if isinstance(self.m, (list, np.ndarray)):
            self.perm = self.m

    def get_indices(self):
        closed_Sobol = {}
        shapley = np.zeros(self.dim)

        if self.agg_proc == "subsets":
            for u in powerset(range(self.dim)):
                if len(u) == 0:
                    closed_Sobol[u] = 0

                elif len(u) == self.dim:
                    closed_Sobol[u] = self.var
                    for i in range(len(u)):
                        shapley[u[i]] += (
                            1
                            / binom(self.dim - 1, len(u) - 1)
                            * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                        )
                else:
                    closed_Sobol[u] = self.get_closed_sobol(u)

                    if len(u) == 1:
                        shapley[u[0]] += (
                            1
                            / binom(self.dim - 1, len(u) - 1)
                            * (closed_Sobol[u] - closed_Sobol[()])
                        )

                    else:
                        for i in range(len(u)):
                            shapley[u[i]] += (
                                1
                                / binom(self.dim - 1, len(u) - 1)
                                * (
                                    closed_Sobol[u]
                                    - closed_Sobol[tuple(np.delete(u, i))]
                                )
                            )

            return shapley / self.var / self.dim

        elif self.agg_proc == "rand_perm":
            pass


class ShapleyMCkNN(BaseShapleyEstimator):
    def __init__(self, X, Y, standardisation=False, agg_proc="subsets", **kwargs):

        super().__init__(agg_proc, **kwargs)

        N, self.dim = X.shape
        self.Nu = kwargs.get("Nu", None)
        if self.Nu is None:
            self.Nu = N

        if standardisation:
            marginal_esps = np.mean(X, axis=0)
            marginal_stds = np.std(X, axis=0, ddof=1)
            Z = (X - marginal_esps) / marginal_stds
        else:
            Z = X

        self.X = Z
        self.Y = Y

        if self.agg_proc == "rand_perm":
            self._gen_perms()

        self._build()

    def _build(self):
        self.esp = np.mean(self.Y)
        self.var = np.var(self.Y, ddof=1)
        self.get_closed_sobol = lambda u: (
            csobol_PF_gd(u, self.X, self.Y, self.Nu) - self.esp**2
        )


class ShapleyMC(BaseShapleyEstimator):
    def __init__(self, phi, input_distr, Nv=10**4, Nu=1, agg_proc="subsets", **kwargs):

        super().__init__(agg_proc, **kwargs)

        self.phi = phi
        self.input_distr = input_distr
        self.dim = self.input_distr.getDimension()
        self.Nv = Nv
        self.Nu = Nu

        if self.agg_proc == "rand_perm":
            self._gen_perms()

        self._build()

    def _build(self):
        X = self.input_distr.getSample(self.Nv)
        Y = np.array(self.phi(X)).flatten()
        self.esp = np.mean(Y)
        self.var = np.var(Y, ddof=1)
        self.get_closed_sobol = lambda u: (
            csobol_PF(u, self.phi, self.input_distr, self.Nu) - self.esp**2
        )


class ShapleyISCVkNN(BaseShapleyEstimator):
    def __init__(self, phi, input_distr, N, agg_proc="subsets", **kwargs):

        super().__init__(agg_proc, **kwargs)

        self.phi = phi
        self.input_distr = input_distr
        self.dim = self.input_distr.getDimension()
        self.N = N

        if self.agg_proc == "subsets":
            self.powerset = powerset(range(self.dim))
            self.subsets = list(self.powerset)[1:-1]
        elif self.agg_proc == "rand_perm":
            self._gen_perms()
            self.subsets = None

        self._build()

    def _build(self):

        (
            g_thetas,
            g_alpha_star,
            beta_stars,
            self.new_input_distr,
            marginal_esps,
            marginal_stds,
        ) = learn_parameters(
            self.phi, self.input_distr, self.N, self.subsets, **self.kwargs
        )

        hat_I, _ = closed_csobol_ISCV_ranks(
            self.phi,
            self.new_input_distr,
            self.N,
            g_thetas,
            g_alpha_star,
            beta_stars,
            self.subsets,
            marginal_esps=marginal_esps,
            marginal_stds=marginal_stds,
            **self.kwargs,
        )

        self.esp = hat_I[-2]
        self.esp2 = hat_I[-1]
        self.var = self.esp2 - self.esp**2
        expectations = dict(zip(self.subsets, hat_I[:-2] - self.esp**2))
        self.get_closed_sobol = lambda u: expectations[u]
