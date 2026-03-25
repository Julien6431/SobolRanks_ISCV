# %%

from gsa_iscv.methods.sobol_estimators import SobolISCVRanks
from gsa_iscv.methods.shapley_estimators import ShapleyISCVkNN
from gsa_iscv.numerical_examples import TestCase

import openturns as ot

test_case = TestCase(name="cantilever_beam", method_sobol="ranks", N_ref=10**3)
phi_cb = test_case.get_phi()
input_distr_cb = test_case.get_input_distr()

# %%

est = ShapleyISCVkNN(phi_cb, input_distr_cb, 10**4, alphas="g_esp_var")
est.get_indices()
# %%
est = SobolISCVRanks(phi_cb, input_distr_cb, 10**4, subsets="total_order")
est.get_indices()
# %%

N = 10**5
inputDesign = ot.SobolIndicesExperiment(input_distr_cb, N).generate()
outputDesign = phi_cb(inputDesign)
mySobol = ot.SaltelliSensitivityAlgorithm(inputDesign, outputDesign, N)
mySobol.getTotalOrderIndices()
