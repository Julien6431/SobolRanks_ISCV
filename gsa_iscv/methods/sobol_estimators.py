import openturns as ot
import openturns.experimental as otexp
import numpy as np

from ..multiple_expectations_algorithms import (
    learn_parameters,
    closed_csobol_ISCV_ranks,
)


class SobolRanks:
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y
        self.mySobol = otexp.RankSobolSensitivityAlgorithm(self.X, self.Y)

    def get_indices(self):
        return np.array(self.mySobol.getFirstOrderIndices())

    def get_otSobol(self):
        return self.mySobol


class SobolSaltelli:
    def __init__(self, phi, input_distr, N, **kwargs):
        self.phi = phi
        self.input_distr = input_distr
        self.N = N
        self.mySobol = self._build()

    def _build(self):
        inputDesign = ot.SobolIndicesExperiment(self.input_distr, self.N).generate()
        outputDesign = self.phi(inputDesign)
        return ot.SaltelliSensitivityAlgorithm(inputDesign, outputDesign, self.N)

    def get_indices(self, **kwargs):
        type_indices = kwargs.get("indices", "first_order")
        if type_indices == "first_order":
            return np.array(self.mySobol.getFirstOrderIndices())
        elif type_indices == "total_order":
            return np.array(self.mySobol.getTotalOrderIndices())
        elif type_indices == "first_total_order":
            return np.array(self.mySobol.getFirstOrderIndices()), np.array(
                self.mySobol.getTotalOrderIndices()
            )

    def get_otSobol(self):
        return self.mySobol


class SobolMEaISCV:
    def __init__(self, **kwargs):
        pass


# class SobolMEaISCVRanks:
#     def __init__(self, phi, input_distr, N, **kwargs):
#         self.phi = phi
#         self.input_distr = input_distr
#         self.N = N
#         self.weights = kwargs.get("weights", np.ones(input_distr.getDimension() + 2))
#         self.expectations = self._build()

#     def _build(self):
#         hat_I_MEaISCV = closed_sobol_MEaISCV_ranks(
#             self.phi, self.weights, self.input_distr, N_max=self.N
#         )
#         return hat_I_MEaISCV

#     def get_indices(self):
#         esp_phi_MEaISCV = self.expectations[-2]
#         var_phi_MEaISCV = self.expectations[-1] - esp_phi_MEaISCV**2
#         return (self.expectations[:-2] - esp_phi_MEaISCV**2) / var_phi_MEaISCV


class SobolISCVRanks:
    def __init__(self, phi, input_distr, N, subsets="first_order", **kwargs):
        self.phi = phi
        self.input_distr = input_distr
        self.dim = self.input_distr.getDimension()
        self.N = N
        self.kwargs = kwargs

        if subsets == "first_order":
            self.subsets_name = "first_order"
            self.subsets = "first_order"
        elif subsets == "total_order":
            self.subsets_name = "total_order"
            self.subsets = [[i] for i in range(self.dim)] + [
                [x for x in range(self.dim) if x != i] for i in range(self.dim)
            ]
        elif isinstance(subsets, list):
            self.subsets = subsets
        else:
            RuntimeError("'subsets' must be a string or a list")

        self.expectations = self._build()

    def _build(self):
        (
            g_thetas,
            g_alpha_star,
            beta_stars,
            self.new_input_distr,
            marginal_esps,
            marginal_stds,
        ) = learn_parameters(self.phi, self.input_distr, self.N, self.subsets)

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

    def get_indices(self):
        esp_phi = self.expectations[-2]
        var_phi = self.expectations[-1] - esp_phi**2
        if self.subsets_name == "total_order":
            sob_indices = (self.expectations[:-2] - esp_phi**2) / var_phi
            sob_indices[self.dim :] = 1 - sob_indices[self.dim :]
            return sob_indices
        else:
            return (self.expectations[:-2] - esp_phi**2) / var_phi
