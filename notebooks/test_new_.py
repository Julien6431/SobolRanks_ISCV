# %%

from gsa_iscv.multiple_expectations_algorithms.utils import compute_weights
from gsa_iscv.multiple_expectations_algorithms.csobol_iscv_rank import learn_parameters
from gsa_iscv.methods.sobol_estimators import SobolRanks
from gsa_iscv.multiple_expectations_algorithms.csobol_iscv_rank import (
    closed_sobol_ISCV_ranks,
)
from gsa_iscv.numerical_examples import TestCase

import openturns as ot
import numpy as np


test_case = TestCase(name="cantilever_beam", method_sobol="ranks", N_ref=10**3)
# test_case = TestCase(name="sobol_g", a=np.arange(1, 7), method_sobol="ranks")
phi_cb = test_case.get_phi()
input_distr_cb = test_case.get_input_distr()

# %%


class SobolISCVRanks:
    def __init__(self, phi, input_distr, N, **kwargs):
        self.phi = phi
        self.input_distr = input_distr
        self.N = N
        self.kwargs = kwargs
        self.expectations, self.beta = self._build()

    def _build(self):
        g_thetas, g_alpha_star, beta_stars = learn_parameters(
            self.phi, self.input_distr, self.N
        )
        hat_I, beta = closed_sobol_ISCV_ranks(
            self.phi,
            self.input_distr,
            self.N,
            g_thetas,
            g_alpha_star,
            beta_stars,
            **self.kwargs,
        )

        return hat_I, beta

    def get_indices(self):
        esp_phi_MEaISCV = self.expectations[-2]
        var_phi_MEaISCV = self.expectations[-1] - esp_phi_MEaISCV**2
        return (self.expectations[:-2] - esp_phi_MEaISCV**2) / var_phi_MEaISCV


for _ in range(20):
    est = SobolISCVRanks(phi_cb, input_distr_cb, 10**4)
    print(est.get_indices())

# %%
