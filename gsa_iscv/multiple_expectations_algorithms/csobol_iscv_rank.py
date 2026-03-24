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


def learn_parameters(func, input_distr, N, subsets, **kwargs):
    dim = func.getInputDimension()
    X = input_distr.getSample(N)
    Y = func(X)
    Xnp = np.array(X)
    Ynp = np.array(Y).flatten()

    if subsets == "first_order":
        nb_esp = dim + 2
    elif isinstance(subsets, list):
        nb_esp = len(subsets) + 2
        # marginal_esps = np.array(input_distr.getMean())
        # marginal_vars = np.diag(np.array(input_distr.getCovariance()))
        # marginal_stds = np.sqrt(marginal_vars)
        # Xnp = (Xnp - marginal_esps) / marginal_stds

    indices = get_indices(Xnp, subsets=subsets)

    hat_I = np.zeros(nb_esp)
    # indices = np.argsort(Xnp, axis=0)
    for i in range(nb_esp - 2):
        indices_i = indices[:, i]
        hat_I[i] = np.mean(Ynp[indices_i[:, 0]] * Ynp[indices_i[:, 1]])
    hat_I[dim] = np.mean(Ynp)
    hat_I[dim + 1] = np.mean(Ynp**2)

    W = Ynp.reshape((-1, 1)) * np.ones((N, nb_esp))
    W[:, -1] = Ynp**2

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
            subsets,
        )
    else:
        alpha_star = alphas

    g_alpha_star = ot.Mixture(g_thetas, alpha_star)

    return g_thetas, g_alpha_star, hat_I


def closed_csobol_ISCV_ranks(
    func,
    input_distr,
    N,
    g_thetas,
    g_alpha_star,
    beta_stars,
    subsets,
    **kwargs,
):
    X_final = g_alpha_star.getSample(N)
    X_final_np = np.array(X_final)
    Y_final = np.array(func(X_final)).flatten()

    indices = get_indices(X_final_np, subsets=subsets)

    W, Wc = compute_weights(
        X_final_np,
        Y_final,
        input_distr,
        g_alpha_star,
        contr_distrs=g_thetas,
        subsets=subsets,
    )
    extend_YfX, extend_hX = get_extend(indices, W, Wc)

    tol = kwargs.get("tol", 1e-8)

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
            obj_function_j,
            np.array([beta_stars[j], beta_stars[j]]),
            tol=tol,
        ).x
        hat_I_final[j] = alpha
        betas[j] = beta
    return hat_I_final, betas


def meaiscv_rank():
    pass
