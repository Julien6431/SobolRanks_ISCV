import numpy as np
import openturns as ot
from scipy.optimize import Bounds, LinearConstraint, minimize


def get_indices(X, subsets="first_order"):
    N, dim = X.shape
    if subsets == "first_order":
        indices = np.zeros((N, dim, 2), dtype=int)
        sorted_indices = np.argsort(X, axis=0)
        for i in range(dim):
            indices[:, i, 0] = sorted_indices[:, i]
            indices[: N - 1, i, 1] = sorted_indices[:, i][1:]
            indices[N - 1, i, 1] = sorted_indices[:, i][0]
    else:
        pass
    return indices


def get_extend(indices, Y_fX, hX=None):
    N, nb_esp = Y_fX.shape
    extend_YfX = np.zeros((N, nb_esp))
    extend_hX = np.zeros((N, nb_esp)) if hX is not None else None
    for j in range(nb_esp - 2):
        indices_j = indices[:, j, :]
        Y_fX_j = Y_fX[:, j]
        extend_YfX[:, j] = Y_fX_j[indices_j[:, 0]] * Y_fX_j[indices_j[:, 1]]
        if extend_hX is not None:
            hX_j = hX[:, j]
            extend_hX[:, j] = hX_j[indices_j[:, 0]] * hX_j[indices_j[:, 1]]

    extend_YfX[:, nb_esp - 2] = Y_fX[:, nb_esp - 2]
    extend_YfX[:, nb_esp - 1] = Y_fX[:, nb_esp - 1]
    if extend_hX is not None:
        extend_hX[:, nb_esp - 2] = hX[:, nb_esp - 2]
        extend_hX[:, nb_esp - 1] = hX[:, nb_esp - 1]
        return extend_YfX, extend_hX

    return extend_YfX


def compute_weights(
    X, Y, input_distr, sampl_distr, contr_distrs=None, subsets="first_order"
):
    _, dim = X.shape
    fX = np.array(input_distr.computePDF(X)).flatten()
    gX = np.array(sampl_distr.computePDF(X)).flatten()

    if subsets == "first_order":
        subsets = [i for i in range(dim)]
    elif isinstance(subsets, list):
        pass
    else:
        RuntimeWarning("subsets must be ...")

    weights = []
    weight_contr = []

    for j, u in enumerate(subsets):
        if isinstance(u, int) or len(u) == 1:
            fXu = np.array(
                input_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
            ).flatten()
            gXu = np.array(
                sampl_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
            ).flatten()
        else:
            fXu = np.array(input_distr.getMarginal(u).computePDF(X[:, u])).flatten()
            gXu = np.array(sampl_distr.getMarginal(u).computePDF(X[:, u])).flatten()
        weight_u = Y * fX / gX * np.sqrt(gXu / fXu)
        weights.append(weight_u)

        if contr_distrs is not None:
            h = contr_distrs[j]
            hX = np.array(h.computePDF(X)).flatten()
            if isinstance(u, int) or len(u) == 1:
                hXu = np.array(
                    h.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
                ).flatten()
            else:
                hXu = np.array(h.getMarginal(u).computePDF(X[:, u])).flatten()
            weight_contr_u = hX / gX * np.sqrt(gXu / hXu)
            weight_contr.append(weight_contr_u)

    weights.append(Y * fX / gX)
    weights.append(Y**2 * fX / gX)

    if contr_distrs is not None:
        hX1 = np.array(contr_distrs[-2].computePDF(X)).flatten()
        hX2 = np.array(contr_distrs[-1].computePDF(X)).flatten()
        weight_contr.append(hX1 / gX)
        weight_contr.append(hX2 / gX)
        return np.array(weights).T, np.array(weight_contr).T

    return np.array(weights).T


def get_alpha_star(
    alpha_0, weights, input_distr, g_thetas, sampl_distr, X, Y, beta, indices=None
):
    Xnp = np.array(X)
    N, dim = Xnp.shape

    def is_weight_alpha_extend(alpha):
        g_alpha = ot.Mixture(g_thetas, alpha)

        YfX, hX = compute_weights(Xnp, Y, input_distr, g_alpha, contr_distrs=g_thetas)
        W_gh = compute_weights(Xnp, np.ones(N), g_alpha, sampl_distr)

        extend_YfX, extend_hX = get_extend(indices, YfX, hX)
        extend_sampl_alpha = get_extend(indices, W_gh)

        # extend_YfX, extend_hX = get_extend(indices, W, Wc)

        # g_alpha_X = np.array(g_alpha.computePDF(X)).flatten()

        # for i in range(dim):
        #     indices_i = indices[:, i, :]
        #     # g_alpha_X = np.array(g_alpha.computePDF(X[indices[i]]))
        #     g_alpha_Xi = np.array(
        #         g_alpha.getMarginal(i).computePDF(X[:, i].reshape((-1, 1)))
        #     ).flatten()

        #     # g_alpha_extend_np[:,i] = g_alpha_X[:-1]*g_alpha_X[1:]/g_alpha_Xi[:-1]
        #     g_alpha_extend_np[:, i] = (
        #         g_alpha_X[indices_i[:, 0]]
        #         * g_alpha_X[indices_i[:, 1]]
        #         / g_alpha_Xi[:-1]
        #     )

        # g_alpha_extend_np[:, dim] = g_alpha_X[:-1]
        # g_alpha_extend_np[:, dim + 1] = g_alpha_X[:-1]

        # # mixture_alpha = np.sum(alpha*g_theta_extend,axis=1)
        # g_alpha_extend_np[g_alpha_extend_np == 0] = np.inf
        return extend_YfX, extend_hX, extend_sampl_alpha

    # extend_YfX, extend_hX = get_extend(indices, W, Wc)

    def f(alpha):
        # W_sampl = is_weight_alpha_extend(alpha)
        # extend_sampl_alpha = get_extend(indices, W_sampl)
        extend_YfX, extend_hX, extend_sampl_alpha = is_weight_alpha_extend(alpha)
        values = extend_YfX - beta * extend_hX
        return np.sum(weights * np.mean(values**2 * extend_sampl_alpha, axis=0))

    constraint = np.ones(dim + 2)

    bounds = Bounds(9 * 1e-12, 1)
    eq_constraint = LinearConstraint(constraint.T, 1, 1)

    res = minimize(
        f, x0=alpha_0, method="SLSQP", bounds=bounds, constraints=eq_constraint
    )
    return res.x


def get_g_theta(X, W=None, indices=None, aux_distr="SG"):
    Xnp = np.array(X)
    N_sample, dim = Xnp.shape
    if W is None:
        W = np.ones((N_sample, dim + 2))

    curr_mixture = []
    if aux_distr == "SG":
        for i in range(dim):
            indices_i = indices[:, i, :]
            Wi = W[:, i]
            Wi = Wi[indices_i[:, 0]] * Wi[indices_i[:, 1]]

            mu_hat = np.mean(
                Wi.reshape((-1, 1)) * Xnp[indices_i[:, 0]], axis=0
            ) / np.mean(Wi)

            Xtmp = Xnp[indices_i[:, 0]] - mu_hat
            Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

            sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

            ot_mu = ot.Point(mu_hat)
            ot_sigma = ot.CovarianceMatrix(sigma_hat)

            curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

            print(mu_hat)

    elif aux_distr == "GM":
        pass

    # Add for the last two expectations
    Wi = W[:, dim]
    mu_hat = np.mean(Wi.reshape((-1, 1)) * Xnp, axis=0) / np.mean(Wi)

    Xtmp = Xnp - mu_hat
    Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

    sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

    ot_mu = ot.Point(mu_hat)
    ot_sigma = ot.CovarianceMatrix(sigma_hat)

    curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

    Wi = W[:, dim + 1]
    mu_hat = np.mean(Wi.reshape((-1, 1)) * Xnp, axis=0) / np.mean(Wi)

    Xtmp = Xnp - mu_hat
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
