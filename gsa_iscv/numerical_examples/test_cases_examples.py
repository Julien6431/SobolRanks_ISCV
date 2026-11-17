import numpy as np
import openturns as ot


def gaussian_linear(dim=3):
    def gl(x):
        return [np.abs(np.sum(x))]

    ot_sobol_g = ot.PythonFunction(dim, 1, gl)

    input_distr = ot.ComposedDistribution(dim * [ot.Normal(0, 1)])

    return ot_sobol_g, input_distr


CANTILEVER_W, CANTILEVER_T, CANTILEVER_L = 3, 4, 5


def cantilever_beam_correlation(rho_lx_ly=0.0, rho_L_lx=0.0, rho_L_ly=0.0):
    """Correlation matrix of the cantilever beam inputs (FX, FY, E, w, t, L).

    The cross-section dimensions l_X = w and l_Y = t and the length L are
    correlated through a Gaussian copula. Since these three marginals are
    Gaussian, the matrix is also their Pearson correlation matrix.
    """
    R = ot.CorrelationMatrix(6)
    R[CANTILEVER_W, CANTILEVER_T] = rho_lx_ly
    R[CANTILEVER_L, CANTILEVER_W] = rho_L_lx
    R[CANTILEVER_L, CANTILEVER_T] = rho_L_ly
    return R


def cantilever_beam(rho_lx_ly=0.0, rho_L_lx=0.0, rho_L_ly=0.0):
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
    marginals = [distr_FX, distr_FY, distr_E, distr_w, distr_t, distr_L]
    if rho_lx_ly == 0 and rho_L_lx == 0 and rho_L_ly == 0:
        input_distr = ot.ComposedDistribution(marginals)
    else:
        R = cantilever_beam_correlation(rho_lx_ly, rho_L_lx, rho_L_ly)
        if not R.isPositiveDefinite():
            raise ValueError(
                "Cantilever beam correlation matrix is not positive definite: "
                f"rho_lx_ly={rho_lx_ly}, rho_L_lx={rho_L_lx}, rho_L_ly={rho_L_ly}"
            )
        input_distr = ot.ComposedDistribution(marginals, ot.NormalCopula(R))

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


def lb2kg(x):
    return 0.4535924 * x


def kg2lb(x):
    return 2.204622 * x


def ft2m(x):
    return 0.3047995 * x


def m2ft(x):
    return 3.28083 * x


def fire_spread_phi(x, input_distr):

    if input_distr.computePDF(x) == 0:
        return 0

    delta, sigma, h, rho_p, m_l, m_d, S_t, U, tan_phi, P = x

    if delta <= 0:
        return 0
    if h <= 0:
        return 0
    if rho_p <= 0:
        return 0
    if S_t >= 1:
        return 0
    if U <= 0:
        return 0
    if P <= 0:
        return 0

    w_0 = 4.8 / 4.8824 * 1 / (1 + np.exp((15 - delta) / 3.5))
    w_0 = kg2lb(w_0) * 0.09290272

    delta = m2ft(delta / 100)
    sigma = 1 / m2ft(0.01 / sigma)
    rho_p = kg2lb(rho_p) * 28.3167
    h = 4184 * h / 1055.87 * 0.4235924
    U = m2ft(U * 10**3) / 60

    Gamma_max = sigma ** (3 / 2) / (495 + 0.0594 * sigma ** (3 / 2))
    beta_op = 3.348 * sigma ** (-0.8189)
    A = 133 * sigma ** (-0.7913)
    theta_star = (301.4 - 305.87 * (m_l - m_d) + 2260 * m_d) / m_l / 2260
    theta = min(1, max(theta_star, 0))
    mu_m = np.exp(-7.3 * P * m_d - (7.3 * theta + 2.13) * (1 - P) * m_l)
    mu_S = min(0.174 * S_t ** (-0.19), 1)
    C = 7.47 * np.exp(-0.133 * sigma ** (0.55))
    B = 0.02526 * sigma ** (0.54)
    E = 0.715 * np.exp(-3.59 * 10 ** (-4) * sigma)
    w_n = w_0 * (1 - S_t)
    rho_b = w_0 / delta
    epsilon = np.exp(-138 / sigma)
    Q_ig = 130.87 + 1054.43 * m_d
    beta = rho_b / rho_p
    Gamma = Gamma_max * (beta / beta_op) ** A * np.exp(A * (1 - beta / beta_op))

    in_exp = (0.792 + 0.681 * sigma ** (0.5)) * (beta + 0.1)
    in_exp = min(in_exp, 709.78)

    ksi = np.exp(in_exp) / (192 + 0.2595 * sigma)
    phi_W = C * U**B * (beta / beta_op) ** (-E)
    phi_S = 5.275 * beta ** (-0.3) * tan_phi**2
    I_R = Gamma * w_n * h * mu_m * mu_S

    return ft2m((I_R * ksi * (1 + phi_W + phi_S)) / (rho_b * epsilon * Q_ig)) * 100 / 60


def fire_spread(rho):

    dim = 10

    distr_delta = ot.LogNormal(2.19, 0.517)
    distr_sigma = ot.TruncatedDistribution(
        ot.LogNormal(3.31, 0.294), 3 / 0.6, ot.TruncatedDistribution.LOWER
    )
    distr_h = ot.LogNormal(8.48, 0.063)
    distr_rho_p = ot.LogNormal(-0.592, 0.219)
    distr_m_l = ot.TruncatedDistribution(
        ot.Normal(1.18, 0.377), 0, ot.TruncatedDistribution.LOWER
    )
    distr_m_d = ot.Normal(0.19, 0.047)
    distr_S_t = ot.TruncatedDistribution(
        ot.Normal(0.049, 0.011), 0, ot.TruncatedDistribution.LOWER
    )
    distr_U = 6.9 * ot.LogNormal(1.0174, 0.5569)
    distr_tan_phi = ot.TruncatedDistribution(
        ot.Normal(0.38, 0.186), 0, ot.TruncatedDistribution.LOWER
    )
    distr_P = ot.TruncatedDistribution(
        ot.LogNormal(-2.19, 0.64), 1, ot.TruncatedDistribution.UPPER
    )

    corr_matrix = ot.CorrelationMatrix(dim)
    corr_matrix[5, 7] = rho

    Copule_normale = ot.NormalCopula(corr_matrix)
    input_distr = ot.ComposedDistribution(
        [
            distr_delta,
            distr_sigma,
            distr_h,
            distr_rho_p,
            distr_m_l,
            distr_m_d,
            distr_S_t,
            distr_U,
            distr_tan_phi,
            distr_P,
        ],
        Copule_normale,
    )

    _fire_spread = lambda x: [fire_spread_phi(x, input_distr=input_distr)]
    ot_fire_spread = ot.PythonFunction(dim, 1, _fire_spread)

    return ot_fire_spread, input_distr


def exp_function(dim=10):
    input_distr = ot.Normal(dim)

    def f(x):
        x = np.asarray(x)
        exp_arr = np.exp(-np.arange(dim) / 10)
        return [np.sum(x**2 * exp_arr)]

    ot_f = ot.PythonFunction(dim, 1, f)

    return ot_f, input_distr


def genz_function(dim):
    input_distr = ot.Normal(dim)

    c = 1
    mu = 2.5 / np.sqrt(dim)

    def f(x):
        x = np.asarray(x)
        sum = np.sum(c * (x - mu) ** 2)
        return [np.exp(-sum)]

    ot_f = ot.PythonFunction(dim, 1, f)

    return ot_f, input_distr
