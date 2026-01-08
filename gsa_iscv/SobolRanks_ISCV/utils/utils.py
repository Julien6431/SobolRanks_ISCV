import numpy as np
import openturns as ot
from scipy.optimize import Bounds, LinearConstraint, minimize


def compute_extend_PDFs(X, Y, input_distr, sampling_distr, g_thetas, splitYf=False):
    Xnp = np.array(X)

    N_sample, dim = Xnp.shape

    f_extend = np.zeros((N_sample - 1, dim + 2))
    sampling_extend = np.zeros((N_sample - 1, dim + 2))
    g_theta_extend = np.zeros((N_sample - 1, dim + 2))

    indices = np.argsort(Xnp, axis=0)

    for i in range(dim):
        indices_i = indices[:, i]
        Yi = Y[indices_i]

        fX = np.array(input_distr.computePDF(X[indices_i]))
        fXi = np.array(input_distr.getMarginal(i).computePDF(X[indices_i][:, i]))

        g_X = np.array(sampling_distr.computePDF(X[indices_i]))
        g_Xi = np.array(sampling_distr.getMarginal(i).computePDF(X[indices_i][:, i]))

        g_theta_i = g_thetas[i]

        g_theta_X = np.array(g_theta_i.computePDF(X[indices_i]))
        g_theta_Xi = np.array(g_theta_i.getMarginal(i).computePDF(X[indices_i][:, i]))

        Wf = fX[:-1] * fX[1:] / fXi[:-1]

        if splitYf:
            f_extend[:, i] = np.array(Wf).flatten()
        else:
            f_extend[:, i] = np.array(Wf * Yi[:-1] * Yi[1:]).flatten()
        sampling_extend[:, i] = np.array(g_X[:-1] * g_X[1:] / g_Xi[:-1]).flatten()
        g_theta_extend[:, i] = np.array(
            g_theta_X[:-1] * g_theta_X[1:] / g_theta_Xi[:-1]
        ).flatten()

    # Add for the last two expectations
    Wf = np.array(input_distr.computePDF(X[:-1]))
    Wg = np.array(sampling_distr.computePDF(X[:-1]))
    Wg_theta_1 = np.array(g_thetas[dim].computePDF(X[:-1]))
    Wg_theta_2 = np.array(g_thetas[dim + 1].computePDF(X[:-1]))

    if splitYf:
        f_extend[:, dim] = (Wf).flatten()
    else:
        f_extend[:, dim] = (Wf * Y[:-1]).flatten()

    sampling_extend[:, dim] = Wg.flatten()
    g_theta_extend[:, dim] = Wg_theta_1.flatten()

    if splitYf:
        f_extend[:, dim + 1] = (Wf).flatten()
    else:
        f_extend[:, dim + 1] = (Wf * Y[:-1] ** 2).flatten()

    sampling_extend[:, dim + 1] = Wg.flatten()
    g_theta_extend[:, dim + 1] = Wg_theta_2.flatten()

    return f_extend, sampling_extend, g_theta_extend


def get_alpha_star(
    alpha_0, weights, f_extend, h_extend, g_theta_extend, g_thetas, X, beta
):
    Xnp = np.array(X)
    N_sample, dim = Xnp.shape
    indices = np.argsort(Xnp, axis=0)

    def g_alpha_extend(alpha):
        g_alpha_extend_np = np.zeros((N_sample - 1, dim + 2))
        g_alpha = ot.Mixture(g_thetas, alpha)

        g_alpha_X = np.array(g_alpha.computePDF(X)).flatten()

        for i in range(dim):
            indices_i = indices[:, i]
            # g_alpha_X = np.array(g_alpha.computePDF(X[indices[i]]))
            g_alpha_Xi = np.array(
                g_alpha.getMarginal(i).computePDF(X[indices_i][:, i])
            ).flatten()

            # g_alpha_extend_np[:,i] = g_alpha_X[:-1]*g_alpha_X[1:]/g_alpha_Xi[:-1]
            g_alpha_extend_np[:, i] = (
                g_alpha_X[indices_i[:-1]] * g_alpha_X[indices_i[1:]] / g_alpha_Xi[:-1]
            )

        g_alpha_extend_np[:, dim] = g_alpha_X[:-1]
        g_alpha_extend_np[:, dim + 1] = g_alpha_X[:-1]

        # mixture_alpha = np.sum(alpha*g_theta_extend,axis=1)
        g_alpha_extend_np[g_alpha_extend_np == 0] = np.inf
        return g_alpha_extend_np

    values = f_extend - beta * g_theta_extend
    b = values**2 / h_extend

    def f(alpha):
        return np.sum(weights * np.mean(b / g_alpha_extend(alpha), axis=0))

    constraint = np.ones(dim + 2)

    bounds = Bounds(9 * 1e-12, 1)
    eq_constraint = LinearConstraint(constraint.T, 1, 1)

    res = minimize(
        f, x0=alpha_0, method="SLSQP", bounds=bounds, constraints=eq_constraint
    )
    return res.x


def get_g_theta(X, f_extend, sampling_extend, aux_distr="SG"):
    Xnp = np.array(X)
    N_sample, dim = Xnp.shape

    curr_mixture = []

    if aux_distr == "SG":
        for i in range(dim):
            indices_i = np.argsort(Xnp[:, i])
            Wi = f_extend[:, i] / sampling_extend[:, i]

            mu_hat = np.mean(
                Wi.reshape((-1, 1)) * Xnp[indices_i[:-1]], axis=0
            ) / np.mean(Wi)

            Xtmp = Xnp[indices_i[:-1]] - mu_hat
            Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

            sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

            ot_mu = ot.Point(mu_hat)
            ot_sigma = ot.CovarianceMatrix(sigma_hat)

            curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

    elif aux_distr == "GM":
        pass

    # Add for the last two expectations
    Wi = f_extend[:, dim] / sampling_extend[:, dim]
    mu_hat = np.mean(Wi.reshape((-1, 1)) * Xnp[:-1], axis=0) / np.mean(Wi)

    Xtmp = Xnp[:-1] - mu_hat
    Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

    sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

    ot_mu = ot.Point(mu_hat)
    ot_sigma = ot.CovarianceMatrix(sigma_hat)

    curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

    Wi = f_extend[:, dim + 1] / sampling_extend[:, dim + 1]
    mu_hat = np.mean(Wi.reshape((-1, 1)) * Xnp[:-1], axis=0) / np.mean(Wi)

    Xtmp = Xnp[:-1] - mu_hat
    Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

    sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

    ot_mu = ot.Point(mu_hat)
    ot_sigma = ot.CovarianceMatrix(sigma_hat)

    curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

    return curr_mixture


def get_beta_stars(f_extend, g_alpha_extend, g_theta_extend):
    _, nb_esp = f_extend.shape
    beta_stars = np.zeros(nb_esp)
    dim = nb_esp - 2

    for i in range(nb_esp - 2):
        first_term_in_cov = f_extend[:, i] / g_alpha_extend[:, i]
        second_term_in_cov = g_theta_extend[:, i] / g_alpha_extend[:, i]

        m1, m2 = np.mean(first_term_in_cov), np.mean(second_term_in_cov)
        covariance_numerator = np.mean(first_term_in_cov * second_term_in_cov) - m1 * m2

        variance_denominator = np.var(second_term_in_cov, ddof=1)

        beta_stars[i] = covariance_numerator / variance_denominator

    # Add for the last two expectations
    first_term_in_cov = f_extend[:, dim] / g_alpha_extend[:, dim]
    second_term_in_cov = g_theta_extend[:, dim] / g_alpha_extend[:, dim]

    m1, m2 = np.mean(first_term_in_cov), np.mean(second_term_in_cov)
    covariance_numerator = np.mean(first_term_in_cov * second_term_in_cov) - m1 * m2

    variance_denominator = np.var(second_term_in_cov, ddof=1)

    beta_stars[dim] = covariance_numerator / variance_denominator

    first_term_in_cov = f_extend[:, dim + 1] / g_alpha_extend[:, dim + 1]
    second_term_in_cov = g_theta_extend[:, dim + 1] / g_alpha_extend[:, dim + 1]

    m1, m2 = np.mean(first_term_in_cov), np.mean(second_term_in_cov)
    covariance_numerator = np.mean(first_term_in_cov * second_term_in_cov) - m1 * m2

    variance_denominator = np.var(second_term_in_cov, ddof=1)

    beta_stars[dim + 1] = covariance_numerator / variance_denominator

    return beta_stars


def get_beta_stars_1step(X, Y, f_extend, g_alpha_extend, g_theta_extend):
    _, nb_esp = f_extend.shape
    beta_stars = np.zeros(nb_esp)
    dim = nb_esp - 2
    Xnp = np.array(X)
    indices = np.argsort(Xnp, axis=0)
    Y = Y.flatten()

    for i in range(nb_esp - 2):
        indices_i = indices[:, i]
        Yi = Y[indices_i]

        first_expectation = (
            Yi[:-1] * Yi[1:] * g_theta_extend[:, i] / g_alpha_extend[:, i]
        )
        second_expectation = Yi[:-1] * Yi[1:]
        third_expectation = g_theta_extend[:, i] / f_extend[:, i]

        m1, m2 = np.mean(second_expectation), np.mean(third_expectation)
        covariance_numerator = (
            np.mean(first_expectation) - m1 * m2
            # + 1
            # / len(second_expectation)
            # * np.cov(second_expectation.flatten(), third_expectation.flatten(), ddof=1)[
            #     0, 1
            # ]
        )

        esp1_var = g_theta_extend[:, i] ** 2 / g_alpha_extend[:, i] / f_extend[:, i]
        esp2_var = g_theta_extend[:, i] / f_extend[:, i]
        variance_denominator = (
            np.mean(esp1_var)
            - np.mean(esp2_var) ** 2
            + 1 / len(esp2_var) * np.var(esp2_var, ddof=1)
        )

        beta_stars[i] = covariance_numerator / variance_denominator

    # Add for the last two expectations
    first_expectation = Y[:-1] * g_theta_extend[:, dim] / g_alpha_extend[:, dim]
    second_expectation = Y[:-1]
    third_expectation = g_theta_extend[:, dim] / f_extend[:, dim]

    m1, m2 = np.mean(second_expectation), np.mean(third_expectation)
    covariance_numerator = (
        np.mean(first_expectation) - m1 * m2
        # + 1
        # / len(second_expectation)
        # * np.cov(second_expectation.flatten(), third_expectation.flatten(), ddof=1)[
        #     0, 1
        # ]
    )

    esp1_var = g_theta_extend[:, dim] ** 2 / g_alpha_extend[:, dim] / f_extend[:, dim]
    esp2_var = g_theta_extend[:, dim] / f_extend[:, dim]
    variance_denominator = (
        np.mean(esp1_var)
        - np.mean(esp2_var) ** 2
        + 1 / len(esp2_var) * np.var(esp2_var, ddof=1)
    )

    beta_stars[dim] = covariance_numerator / variance_denominator

    first_expectation = (
        Y[:-1] ** 2 * g_theta_extend[:, dim + 1] / g_alpha_extend[:, dim + 1]
    )
    second_expectation = Y[:-1] ** 2
    third_expectation = g_theta_extend[:, dim + 1] / f_extend[:, dim + 1]

    m1, m2 = np.mean(second_expectation), np.mean(third_expectation)
    covariance_numerator = (
        np.mean(first_expectation) - m1 * m2
        # + 1
        # / len(second_expectation)
        # * np.cov(second_expectation.flatten(), third_expectation.flatten(), ddof=1)[
        #     0, 1
        # ]
    )

    esp1_var = (
        g_theta_extend[:, dim + 1] ** 2
        / g_alpha_extend[:, dim + 1]
        / f_extend[:, dim + 1]
    )
    esp2_var = g_theta_extend[:, dim + 1] / f_extend[:, dim + 1]
    variance_denominator = (
        np.mean(esp1_var)
        - np.mean(esp2_var) ** 2
        + 1 / len(esp2_var) * np.var(esp2_var, ddof=1)
    )

    beta_stars[dim + 1] = covariance_numerator / variance_denominator

    return beta_stars
