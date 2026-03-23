import numpy as np
import openturns as ot
from .utils import (
    get_g_theta,
    get_alpha_star,
    compute_weights,
    get_indices,
    get_extend,
)
from scipy.optimize import minimize


def learn_parameters(func, input_distr, N, subsets="first_order", **kwargs):
    dim = func.getInputDimension()
    X = input_distr.getSample(N)
    Xnp = np.array(X)
    Y = func(X)
    Ynp = np.array(Y).flatten()

    if subsets == "first_order":
        nb_esp = dim + 2
    elif isinstance(subsets, list):
        nb_esp = len(subsets) + 2

    m_Y = np.mean(Ynp)
    V_Y = np.var(Ynp, ddof=1)

    hat_I = np.zeros(nb_esp)
    # indices = np.argsort(Xnp, axis=0)
    # for i in range(dim):
    #     indices_i = indices[:, i]
    #     Yi = Ynp[indices_i]
    #     hat_I[i] = np.mean(Yi[:-1] * Yi[1:])
    from gsa_iscv.methods import SobolRanks

    hat_I[:dim] = SobolRanks(X, Y).get_indices() * V_Y + m_Y**2
    hat_I[dim] = np.mean(Ynp)
    hat_I[dim + 1] = np.mean(Ynp**2)

    W = Ynp.reshape((-1, 1)) * np.ones((N, dim + 2))
    W[:, -1] = Ynp**2

    indices = get_indices(Xnp, subsets=subsets)
    g_thetas = get_g_theta(X, W=W, indices=indices)

    alphas = kwargs.get("alphas", None)

    if alphas is None:
        weights = kwargs.get("weights", np.ones(nb_esp))
        alpha0 = np.sqrt(weights) * hat_I
        alpha0 = alpha0 / np.sum(alpha0)
        alpha_star = get_alpha_star(
            alpha0,
            weights,
            input_distr,
            g_thetas,
            input_distr,
            Xnp,
            Ynp,
            hat_I,
            indices,
        )
    else:
        alpha_star = alphas

    g_alpha_star = ot.Mixture(g_thetas, alpha_star)

    return g_thetas, g_alpha_star, hat_I


def closed_csobol_ISCV_ranks(func, input_distr, N, g_thetas, g_alpha_star, beta_stars):
    X_final = g_alpha_star.getSample(N)
    X_final_np = np.array(X_final)
    Y_final = np.array(func(X_final)).flatten()

    indices = get_indices(X_final_np, subsets="first_order")

    # def compute_weights2(
    #     X, Y, input_distr, sampl_distr, contr_distrs, subsets="first_order"
    # ):
    #     _, dim = X.shape
    #     fX = np.array(input_distr.computePDF(X)).flatten()
    #     gX = np.array(sampl_distr.computePDF(X)).flatten()

    #     subsets = [i for i in range(dim)]

    #     weights_f = []
    #     weights_g = []
    #     weights_h = []

    #     for j, u in enumerate(subsets):
    #         h = contr_distrs[j]
    #         hX = np.array(h.computePDF(X)).flatten()

    #         fXu = np.array(
    #             input_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
    #         ).flatten()
    #         gXu = np.array(
    #             sampl_distr.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
    #         ).flatten()

    #         hXu = np.array(
    #             h.getMarginal(u).computePDF(X[:, u].reshape((-1, 1)))
    #         ).flatten()

    #         weights_f.append(Y * fX / np.sqrt(fXu))
    #         weights_g.append(gX / np.sqrt(gXu))
    #         weights_h.append(hX / np.sqrt(hXu))

    #         # weight_u = Y * fX / gX * np.sqrt(gXu / fXu)
    #         # weights.append(weight_u)
    #         # weight_contr_u = hX / gX * np.sqrt(gXu / hXu)
    #         # weight_contr.append(weight_contr_u)

    #     weights_f.append(Y * fX)
    #     weights_f.append(Y**2 * fX)
    #     weights_g.append(gX)
    #     weights_g.append(gX)
    #     weights_h.append(hX)
    #     weights_h.append(hX)

    #     weights_f = np.array(weights_f).T
    #     weights_g = np.array(weights_g).T
    #     weights_h = np.array(weights_h).T

    #     extend_YfX = np.zeros((N, dim + 2))
    #     extend_gX = np.zeros((N, dim + 2))
    #     extend_hX = np.zeros((N, dim + 2))
    #     for j in range(dim):
    #         indices_j = indices[:, j, :]
    #         Y_fX_j = weights_f[:, j]
    #         gX_j = weights_g[:, j]
    #         hX_j = weights_h[:, j]
    #         extend_YfX[:, j] = Y_fX_j[indices_j[:, 0]] * Y_fX_j[indices_j[:, 1]]
    #         extend_gX[:, j] = gX_j[indices_j[:, 0]] * gX_j[indices_j[:, 1]]
    #         extend_hX[:, j] = hX_j[indices_j[:, 0]] * hX_j[indices_j[:, 1]]

    #     extend_YfX[:, dim] = weights_f[:, dim]
    #     extend_YfX[:, dim + 1] = weights_f[:, dim + 1]
    #     extend_gX[:, dim] = weights_g[:, dim]
    #     extend_gX[:, dim + 1] = weights_g[:, dim + 1]
    #     extend_hX[:, dim] = weights_h[:, dim]
    #     extend_hX[:, dim + 1] = weights_h[:, dim + 1]

    #     return extend_YfX, extend_gX, extend_hX

    # return np.array(weights_f).T, np.array(weights_g).T, np.array(weights_h).T
    # hX1 = np.array(contr_distrs[-2].computePDF(X)).flatten()
    # hX2 = np.array(contr_distrs[-1].computePDF(X)).flatten()
    # weight_contr.append(hX1 / gX)
    # weight_contr.append(hX2 / gX)

    W, Wc = compute_weights(
        X_final_np,
        Y_final,
        input_distr,
        g_alpha_star,
        contr_distrs=g_thetas,
        subsets="first_order",
    )
    extend_YfX, extend_hX = get_extend(indices, W, Wc)

    # extend_YfX, extend_gX, extend_hX = compute_weights2(
    #     X_final_np,
    #     Y_final,
    #     input_distr,
    #     g_alpha_star,
    #     contr_distrs=g_thetas,
    #     subsets="first_order",
    # )

    _, nb_esp = extend_YfX.shape
    hat_I_final = np.zeros(nb_esp)
    betas = np.zeros(nb_esp)
    for j in range(nb_esp):

        def obj_function_j(x):
            a, b = x
            values_final = extend_YfX - b * extend_hX
            vector = values_final[:, j] + b - a
            return np.mean(vector**2)

        alpha, beta = minimize(
            obj_function_j, np.array([beta_stars[j], beta_stars[j]]), tol=1e-8
        ).x
        hat_I_final[j] = alpha
        betas[j] = beta
    return hat_I_final, betas


def meaiscv_rank():
    pass
