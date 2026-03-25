from scipy.special import binom
import numpy as np
import itertools


from ..multiple_expectations_algorithms import (
    learn_parameters,
    closed_csobol_ISCV_ranks,
)


def powerset(iterable):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    s = list(iterable)
    return itertools.chain.from_iterable(
        itertools.combinations(s, r) for r in range(len(s) + 1)
    )


class BaseShapleyEstimator:
    def __init__(self, phi, input_distr, N, agg_proc="subsets", **kwargs):
        self.phi = phi
        self.input_distr = input_distr
        self.dim = self.input_distr.getDimension()
        self.N = N
        self.agg_proc = agg_proc

        if self.agg_proc == "subsets":
            subsets = powerset(range(self.dim))
            self.subsets = list(subsets)[1:-1]

        elif self.agg_proc == "rand_perm":
            pass

        self.kwargs = kwargs

        self.expectations = self._build()

    def _build(self):
        pass

    def get_indices(self):
        esp_phi = self.expectations[-2]
        var_phi = self.expectations[-1] - esp_phi**2
        closed_Sobol = dict(zip(self.subsets, self.expectations[:-2] - esp_phi**2))
        closed_Sobol[()] = 0
        closed_Sobol[tuple(range(self.dim))] = var_phi

        shapley = np.zeros(self.dim)

        if self.agg_proc == "subsets":
            for u in closed_Sobol:
                if len(u) == self.dim:
                    for i in range(len(u)):
                        shapley[u[i]] += (
                            1
                            / binom(self.dim - 1, len(u) - 1)
                            * (closed_Sobol[u] - closed_Sobol[tuple(np.delete(u, i))])
                        )
                else:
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

            return shapley / var_phi / self.dim


# class ShapleyMCkNN:
#     def __init__(self, X, Y, standardisation=False):
#         self.X = X
#         self.Y = Y


# class ShapleyMC(BaseShapleyEstimator):
#     def _build(self):
#         pass


class ShapleyISCVkNN(BaseShapleyEstimator):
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

        return hat_I
