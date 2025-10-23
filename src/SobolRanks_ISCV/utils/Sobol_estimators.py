import numpy as np
import openturns as ot


def rank_sobol(X, Y):
    N, dim = X.shape
    PF = np.zeros(dim)

    mean_Y = np.mean(Y)
    var_Y = np.var(Y, ddof=1)

    for i in range(dim):
        indices_i = np.argsort(X[:, i])
        Yi = Y[indices_i]
        PF[i] = 1 / (N - 1) * np.sum(Yi[:-1] * Yi[1:])

    return (PF - mean_Y**2) / var_Y


def compute_sobol_MC(phi, input_distr, N):
    dim = input_distr.getDimension()

    X1 = input_distr.getSample(N)
    X2 = input_distr.getSample(N)
    Y = phi(X1)

    X1 = np.array(X1)
    X2 = np.array(X2)
    Y = np.array(Y)

    esp_phi = np.mean(Y)
    esp_phi_square = np.mean(Y**2)
    var_phi = np.var(Y, ddof=1)

    sobols = np.zeros(dim)
    hat_I = np.zeros(dim + 2)

    hat_I[-2] = esp_phi
    hat_I[-1] = esp_phi_square

    for i in range(dim):
        u_arr = np.array([i])
        com_u = np.delete(np.arange(dim), i)

        Xu = np.zeros((N, dim))
        Xu[:, u_arr] = X1[:, u_arr]
        Xu[:, com_u] = X2[:, com_u]

        Yu = np.array(phi(ot.Sample(Xu)))

        sobols[i] = np.mean(Y * Yu) - esp_phi**2
        hat_I[i] = np.mean(Y * Yu)

    return sobols / var_phi, hat_I


# # %%
# im = ishigami_function.IshigamiModel()
# size = 500
# ot.RandomGenerator.SetSeed(10)
# X = im.inputDistribution.getSample(size)
# Y = im.model(X)
# mySobol = otexp.RankSobolSensitivityAlgorithm(X, Y)
# indices_ot = mySobol.getFirstOrderIndices()

# indices = rank_sobol(np.array(X), np.array(Y))

# print("First order indices openturns:", indices_ot)
# print("First order indices:", indices)
# %%
