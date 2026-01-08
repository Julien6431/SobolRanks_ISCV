# %% Modules

import numpy as np
import openturns as ot
import matplotlib.pyplot as plt
from SquareF import SquareF
from TestCases import TestCase
import openturns.experimental as otexp

import warnings

warnings.filterwarnings("ignore", module="scipy")

from gsa_iscv.Sobol_estimation_ranks import (
    sobol_MEaISCV_ranks,
    sobol_ISCV_1step,
    learn_parameters,
)

from gsa_iscv.utils.plot_figures import plot_boxplots

from tqdm import tqdm

test_case = TestCase(name="cantilever_beam", method_sobol="ranks")
# test_case = TestCase(name="sobol_g", a=np.arange(1, 7), method_sobol="ranks")
phi = test_case.get_phi()
input_distr = test_case.get_input_distr()

N = 10**4
n_rep = 10**2
sobol_ranks = np.zeros((n_rep, test_case.dim))
sobol_PF = np.zeros((n_rep, test_case.dim))
sobol_ranks_ISCV = np.zeros((n_rep, test_case.dim))
sobol_ranks_MEaISCV = np.zeros((n_rep, test_case.dim))
betas = np.zeros((n_rep, test_case.dim + 2))

for n in tqdm(range(n_rep)):
    X = input_distr.getSample(N)
    Y = phi(X)
    mySobol = otexp.RankSobolSensitivityAlgorithm(X, Y)
    sobol_ranks[n] = np.array(mySobol.getFirstOrderIndices())

    inputDesign = ot.SobolIndicesExperiment(
        input_distr, N // (test_case.dim + 1)
    ).generate()
    outputDesign = phi(inputDesign)
    sensitivityAnalysis = ot.SaltelliSensitivityAlgorithm(
        inputDesign, outputDesign, N // (test_case.dim + 1)
    )
    sobol_PF[n] = np.array(sensitivityAnalysis.getFirstOrderIndices())

    g_thetas, g_alpha_star, beta_stars = learn_parameters(phi, input_distr, 10**4)
    hat_I, beta_stars = sobol_ISCV_1step(
        phi,
        input_distr,
        N,
        g_thetas,
        g_alpha_star,
        beta_stars,
        estimator="least_squares",
    )
    betas[n] = beta_stars
    esp_phi = hat_I[-2]
    var_phi = hat_I[-1] - esp_phi**2
    sobol_ranks_ISCV[n] = (hat_I[:-2] - esp_phi**2) / var_phi

    hat_I_MEaISCV = sobol_MEaISCV_ranks(
        phi, np.ones(test_case.dim + 2), input_distr, N_max=N
    )

    esp_phi_MEaISCV = hat_I_MEaISCV[-2]
    var_phi_MEaISCV = hat_I_MEaISCV[-1] - esp_phi_MEaISCV**2
    sobol_ranks_MEaISCV[n] = (hat_I_MEaISCV[:-2] - esp_phi_MEaISCV**2) / var_phi_MEaISCV

np.savez(
    "numerical_tests/data/" + test_case.name + ".npz",
    ref_values=test_case.get_Sobol_refValues(),
    sobolPF=sobol_PF,
    sobolRanks=sobol_ranks,
    sobolRanksISCV=sobol_ranks_ISCV,
    sobolRanksMEaISCV=sobol_ranks_MEaISCV,
)

fig, ax = plot_boxplots(
    "numerical_tests/data/" + test_case.name + ".npz",
    "Boxplots Sobol indices" + test_case.name,
)
fig.savefig("Figures/" + test_case.name + ".pdf", bbox_inches="tight", dpi=700)
