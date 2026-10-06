import numpy as np
import openturns as ot
from scipy.optimize import Bounds, LinearConstraint, minimize
from sklearn.neighbors import NearestNeighbors


def get_indices(X, subsets="first_order"):
    N, dim = X.shape
    if subsets == "first_order":  # or set(subsets) == {i for i in range(dim)}:
        indices = np.zeros((N, dim, 2), dtype=int)
        sorted_indices = np.argsort(X, axis=0)
        for i in range(dim):
            indices[:, i, 0] = sorted_indices[:, i]
            indices[: N - 1, i, 1] = sorted_indices[:, i][1:]
            indices[N - 1, i, 1] = sorted_indices[:, i][0]
    elif isinstance(subsets, list):
        indices = np.zeros((N, len(subsets), 2), dtype=int)
        for i, u in enumerate(subsets):
            nbrs = NearestNeighbors(n_neighbors=2, algorithm="ball_tree").fit(X[:, u])
            _, indices_u = nbrs.kneighbors(X[:, u])
            indices[:, i, :] = indices_u
    else:
        raise ValueError("subsets must be 'first_order' or a list of subsets")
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
    X,
    Y,
    input_distr,
    sampl_distr,
    contr_distrs=None,
    subsets="first_order",
    fX=None,
    fXu=None,
    gX=None,
    gXu=None,
    hX_cache=None,
    hXu_cache=None,
):
    _, dim = X.shape
    if fX is None:
        fX = np.array(input_distr.computePDF(X)).flatten()
    if gX is None:
        gX = np.array(sampl_distr.computePDF(X)).flatten()

    if subsets == "first_order":
        subsets = [i for i in range(dim)]
    elif isinstance(subsets, list):
        pass
    else:
        raise ValueError("subsets must be 'first_order' or a list of subsets")

    if fXu is None:
        fXu = []
        gXu = []
        for u in subsets:
            if isinstance(u, int) or len(u) == 1:
                fXu_u = np.array(
                    input_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
                ).flatten()
                gXu_u = np.array(
                    sampl_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
                ).flatten()
            else:
                fXu_u = np.array(
                    input_distr.getMarginal(u).computePDF(X[:, u])
                ).flatten()
                gXu_u = np.array(
                    sampl_distr.getMarginal(u).computePDF(X[:, u])
                ).flatten()
            fXu.append(fXu_u)
            gXu.append(gXu_u)
    elif gXu is None:
        gXu = []
        for u in subsets:
            if isinstance(u, int) or len(u) == 1:
                gXu_u = np.array(
                    sampl_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
                ).flatten()
            else:
                gXu_u = np.array(
                    sampl_distr.getMarginal(u).computePDF(X[:, u])
                ).flatten()
            gXu.append(gXu_u)

    weights = []
    weight_contr = []

    for j, u in enumerate(subsets):
        if isinstance(u, int) or len(u) == 1:
            fXu_j = fXu[j]
            gXu_j = gXu[j]
        else:
            fXu_j = fXu[j]
            gXu_j = gXu[j]
        weight_u = Y * fX / gX * np.sqrt(gXu_j / fXu_j)
        weights.append(weight_u)

        if contr_distrs is not None:
            h = contr_distrs[j]
            if hX_cache is None:
                hX = np.array(h.computePDF(X)).flatten()
            else:
                hX = hX_cache[j]
            if hXu_cache is None:
                if isinstance(u, int) or len(u) == 1:
                    hXu = np.array(
                        h.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
                    ).flatten()
                else:
                    hXu = np.array(h.getMarginal(u).computePDF(X[:, u])).flatten()
            else:
                hXu = hXu_cache[j][j]
            weight_contr_u = hX / gX * np.sqrt(gXu_j / hXu)
            weight_contr.append(weight_contr_u)

    weights.append(Y * fX / gX)
    weights.append(Y**2 * fX / gX)

    if contr_distrs is not None:
        if hX_cache is None:
            hX1 = np.array(contr_distrs[-2].computePDF(X)).flatten()
            hX2 = np.array(contr_distrs[-1].computePDF(X)).flatten()
        else:
            hX1 = hX_cache[-2]
            hX2 = hX_cache[-1]
        weight_contr.append(hX1 / gX)
        weight_contr.append(hX2 / gX)
        return np.array(weights).T, np.array(weight_contr).T

    return np.array(weights).T


def get_alpha_star(
    alpha_0,
    weights,
    input_distr,
    g_thetas,
    sampl_distr,
    X,
    Y,
    beta,
    indices,
    subsets,
    g_mixture=None,
):
    Xnp = np.array(X)
    N, _ = Xnp.shape

    if g_mixture is None:
        g_mixture = g_thetas
    nb_mix = len(alpha_0)

    if subsets == "first_order":
        subsets_list = [i for i in range(Xnp.shape[1])]
    elif isinstance(subsets, list):
        subsets_list = subsets
    else:
        raise ValueError("subsets must be 'first_order' or a list of subsets")

    fX = np.array(input_distr.computePDF(Xnp)).flatten()
    fXu = []
    gX_base = np.array(sampl_distr.computePDF(Xnp)).flatten()
    gXu_base = []
    component_pdf_X = np.column_stack(
        [np.array(dist.computePDF(Xnp)).flatten() for dist in g_mixture]
    )
    component_pdf_u = []
    hX_cache = [np.array(dist.computePDF(Xnp)).flatten() for dist in g_thetas]
    hXu_cache = []

    for u in subsets_list:
        if isinstance(u, int) or len(u) == 1:
            fXu_u = np.array(
                input_distr.getMarginal(u).computePDF(Xnp[:, u].reshape((-1, 1)))
            ).flatten()
            gXu_u = np.array(
                sampl_distr.getMarginal(u).computePDF(Xnp[:, u].reshape((-1, 1)))
            ).flatten()
        else:
            fXu_u = np.array(input_distr.getMarginal(u).computePDF(Xnp[:, u])).flatten()
            gXu_u = np.array(sampl_distr.getMarginal(u).computePDF(Xnp[:, u])).flatten()
        fXu.append(fXu_u)
        gXu_base.append(gXu_u)

        if isinstance(u, int) or len(u) == 1:
            component_pdf_u.append(
                np.column_stack(
                    [
                        np.array(
                            dist.getMarginal(u).computePDF(Xnp[:, u].reshape((-1, 1)))
                        ).flatten()
                        for dist in g_mixture
                    ]
                )
            )
        else:
            component_pdf_u.append(
                np.column_stack(
                    [
                        np.array(dist.getMarginal(u).computePDF(Xnp[:, u])).flatten()
                        for dist in g_mixture
                    ]
                )
            )

        hXu_cache_j = []
        for dist in g_thetas:
            if isinstance(u, int) or len(u) == 1:
                hXu_u = np.array(
                    dist.getMarginal(u).computePDF(Xnp[:, u].reshape((-1, 1)))
                ).flatten()
            else:
                hXu_u = np.array(dist.getMarginal(u).computePDF(Xnp[:, u])).flatten()
            hXu_cache_j.append(hXu_u)
        hXu_cache.append(hXu_cache_j)

    def is_weight_alpha_extend(alpha):
        alpha = np.asarray(alpha, dtype=float)
        gX_alpha = component_pdf_X @ alpha
        gXu_alpha = [pdf_u @ alpha for pdf_u in component_pdf_u]

        YfX, hX = compute_weights(
            Xnp,
            Y,
            input_distr,
            None,
            contr_distrs=g_thetas,
            subsets=subsets,
            fX=fX,
            fXu=fXu,
            gX=gX_alpha,
            gXu=gXu_alpha,
            hX_cache=hX_cache,
            hXu_cache=hXu_cache,
        )
        W_gh = compute_weights(
            Xnp,
            np.ones(N),
            None,
            None,
            subsets=subsets,
            fX=gX_alpha,
            fXu=gXu_alpha,
            gX=gX_base,
            gXu=gXu_base,
        )

        extend_YfX, extend_hX = get_extend(indices, YfX, hX)
        extend_sampl_alpha = get_extend(indices, W_gh)

        return extend_YfX, extend_hX, extend_sampl_alpha

    def f(alpha):
        extend_YfX, extend_hX, extend_sampl_alpha = is_weight_alpha_extend(alpha)
        values = extend_YfX - beta * extend_hX
        return np.sum(weights * np.mean(values**2 * extend_sampl_alpha, axis=0))

    constraint = np.ones(nb_mix)

    bounds = Bounds(1e-6, 1)
    eq_constraint = LinearConstraint(constraint.T, 1, 1)

    res = minimize(
        f, x0=alpha_0, method="SLSQP", bounds=bounds, constraints=eq_constraint
    )
    return res.x


def get_g_theta(X, W=None, indices=None, aux_distr="SG"):
    Xnp = np.array(X)
    _, dim = Xnp.shape
    if indices is None:
        raise RuntimeError("Indices must be not None")
    N, nb_sob, _ = indices.shape
    nb_esp = nb_sob + 2
    if W is None:
        W = np.ones((N, nb_esp))

    curr_mixture = []
    if aux_distr == "SG":
        for i in range(nb_sob):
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

    elif aux_distr == "GM":
        pass

    Wi = W[:, -2]
    mu_hat = np.mean(Wi.reshape((-1, 1)) * Xnp, axis=0) / np.mean(Wi)

    Xtmp = Xnp - mu_hat
    Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

    sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

    ot_mu = ot.Point(mu_hat)
    ot_sigma = ot.CovarianceMatrix(sigma_hat)

    curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

    Wi = W[:, -1]
    mu_hat = np.mean(Wi.reshape((-1, 1)) * Xnp, axis=0) / np.mean(Wi)

    Xtmp = Xnp - mu_hat
    Xo = np.sqrt(Wi).reshape((-1, 1)) * (Xtmp)

    sigma_hat = np.matmul(Xo.T, Xo) / np.sum(Wi) + 1e-6 * np.eye(dim)

    ot_mu = ot.Point(mu_hat)
    ot_sigma = ot.CovarianceMatrix(sigma_hat)

    curr_mixture.append(ot.Normal(ot_mu, ot_sigma))

    return curr_mixture


# def get_beta_stars(f_extend, g_alpha_extend, g_theta_extend):
#     _, nb_esp = f_extend.shape
#     beta_stars = np.zeros(nb_esp)
#     dim = nb_esp - 2

#     for i in range(nb_esp - 2):
#         first_term_in_cov = f_extend[:, i] / g_alpha_extend[:, i]
#         second_term_in_cov = g_theta_extend[:, i] / g_alpha_extend[:, i]

#         m1, m2 = np.mean(first_term_in_cov), np.mean(second_term_in_cov)
#         covariance_numerator = np.mean(first_term_in_cov * second_term_in_cov) - m1 * m2

#         variance_denominator = np.var(second_term_in_cov, ddof=1)

#         beta_stars[i] = covariance_numerator / variance_denominator

#     # Add for the last two expectations
#     first_term_in_cov = f_extend[:, dim] / g_alpha_extend[:, dim]
#     second_term_in_cov = g_theta_extend[:, dim] / g_alpha_extend[:, dim]

#     m1, m2 = np.mean(first_term_in_cov), np.mean(second_term_in_cov)
#     covariance_numerator = np.mean(first_term_in_cov * second_term_in_cov) - m1 * m2

#     variance_denominator = np.var(second_term_in_cov, ddof=1)

#     beta_stars[dim] = covariance_numerator / variance_denominator

#     first_term_in_cov = f_extend[:, dim + 1] / g_alpha_extend[:, dim + 1]
#     second_term_in_cov = g_theta_extend[:, dim + 1] / g_alpha_extend[:, dim + 1]

#     m1, m2 = np.mean(first_term_in_cov), np.mean(second_term_in_cov)
#     covariance_numerator = np.mean(first_term_in_cov * second_term_in_cov) - m1 * m2

#     variance_denominator = np.var(second_term_in_cov, ddof=1)

#     beta_stars[dim + 1] = covariance_numerator / variance_denominator

#     return beta_stars
