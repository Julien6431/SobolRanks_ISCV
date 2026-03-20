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
from gsa_iscv.methods.sobol_estimators import SobolRanks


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
    hat_I[:dim] = SobolRanks(X, Y).get_indices() * V_Y + m_Y**2
    hat_I[dim] = np.mean(Ynp)
    hat_I[dim + 1] = np.mean(Ynp**2)

    W = Ynp.reshape((-1, 1)) * np.ones((N, dim + 2))
    W[:, -1] = Ynp**2

    indices = get_indices(Xnp, subsets=subsets)

    g_thetas = get_g_theta(X, W=W, indices=indices)
    W, Wc = compute_weights(
        Xnp,
        Ynp,
        input_distr,
        input_distr,
        contr_distrs=g_thetas,
        subsets=subsets,
    )

    alphas = kwargs.get("alphas", None)

    if alphas is None:
        weights = kwargs.get("weights", np.ones(nb_esp))
        alpha0 = np.sqrt(weights) * hat_I
        alpha0 = alpha0 / np.sum(alpha0)
        alpha_star = get_alpha_star(
            alpha0,
            weights,
            W,
            Wc,
            g_thetas,
            input_distr,
            X,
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
    W, Wc = compute_weights(
        X_final_np,
        Y_final,
        input_distr,
        g_alpha_star,
        contr_distrs=g_thetas,
        subsets="first_order",
    )
    extend_YfX, extend_hX = get_extend(indices, W, Wc)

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
            obj_function_j, np.array([beta_stars[j], beta_stars[j]])
        ).x
        hat_I_final[j] = alpha
        betas[j] = beta
    return hat_I_final, betas


def meaiscv_rank():
    pass
