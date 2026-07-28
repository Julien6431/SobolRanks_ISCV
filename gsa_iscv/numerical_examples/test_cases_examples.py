import numpy as np
import openturns as ot


def gaussian_linear(dim=3):
    def gl(x):
        return [np.abs(np.sum(x))]

    ot_sobol_g = ot.PythonFunction(dim, 1, gl)

    input_distr = ot.ComposedDistribution(dim * [ot.Normal(0, 1)])

    return ot_sobol_g, input_distr


def cantilever_beam():
    dim = 6

    def fleche(x):
        FX, FY, E, w, t, L = x
        E = 10**9 * E
        D = 4 * L**3 / (E * w * t) * np.sqrt((FX / w**2) ** 2 + (FY / t**2) ** 2)
        return [D]

    ot_fleche = ot.PythonFunction(dim, 1, fleche)

    mu_FX, sigma_FX, _ = ot.LogNormalMuSigmaOverMu(556.8, 0.08).evaluate()
    distr_FX = ot.LogNormal(mu_FX, sigma_FX)
    mu_FY, sigma_FY, _ = ot.LogNormalMuSigmaOverMu(453.6, 0.08).evaluate()
    distr_FY = ot.LogNormal(mu_FY, sigma_FY)
    mu_E, sigma_E, _ = ot.LogNormalMuSigmaOverMu(200, 0.06).evaluate()
    distr_E = ot.LogNormal(mu_E, sigma_E)
    distr_w = ot.Normal(0.062, 0.1 * 0.062)
    distr_t = ot.Normal(0.0987, 0.1 * 0.0987)
    distr_L = ot.Normal(4.29, 0.1 * 4.29)
    input_distr = ot.ComposedDistribution(
        [distr_FX, distr_FY, distr_E, distr_w, distr_t, distr_L]
    )

    return ot_fleche, input_distr


def sobol_function(a=None):
    if a is None:
        a = np.ones(3)
    dim = len(a)

    def sobol_g(x):
        xnp = np.array(x)
        values = (np.abs(4 * xnp - 2) + a) / (1 + a)
        return [np.prod(values)]

    ot_sobol_g = ot.PythonFunction(dim, 1, sobol_g)

    input_distr = ot.ComposedDistribution(dim * [ot.Normal(0, 1)])

    return ot_sobol_g, input_distr
