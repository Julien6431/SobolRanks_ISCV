# %%

import numpy as np
import openturns as ot

from gsa_iscv.methods import MCkNN, Method, ShapleyISCV, SobolISCV
from gsa_iscv.numerical_examples import TestCaseLoader

test_case = TestCaseLoader(name="cantilever_beam")
phi_cb = test_case.get_phi()
input_distr_cb = test_case.get_input_distr()

# %%

est = ShapleyISCV(phi_cb, input_distr_cb, 10**4, alphas="g_esp_var")
est.get_indices()
# %%

X = input_distr_cb.getSample(10**4)
Y = np.array(phi_cb(X)).flatten()
est = MCkNN.from_data(Method(kind="shapley"), np.array(X), Y, standardisation=True)
est.get_indices()
# %%
est = SobolISCV(phi_cb, input_distr_cb, 10**4, method=Method(kind="sobol_total"))
est.get_indices()
# %%

N = 10**5
inputDesign = ot.SobolIndicesExperiment(input_distr_cb, N).generate()
outputDesign = phi_cb(inputDesign)
mySobol = ot.SaltelliSensitivityAlgorithm(inputDesign, outputDesign, N)
mySobol.getFirstOrderIndices(), mySobol.getTotalOrderIndices()

# %%
