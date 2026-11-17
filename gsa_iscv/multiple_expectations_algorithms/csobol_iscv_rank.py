import numpy as np
import openturns as ot
from scipy.optimize import minimize

from .utils import (
    compute_weights,
    get_alpha_star,
    get_extend,
    get_g_theta,
    get_indices,
)


def learn_parameters(func, input_distr, N, subsets, **kwargs):
    dim = func.getInputDimension()
    X = input_distr.getSample(N)
    Y = func(X)
    Xnp = np.array(X)
    Ynp = np.array(Y).flatten()
    if subsets == "first_order":
        nb_esp = dim + 2
        Znp = Xnp
        new_input_distr = input_distr
        marginal_esps, marginal_stds = None, None
    elif isinstance(subsets, list):
        nb_esp = len(subsets) + 2
        marginal_esps = np.array(input_distr.getMean())
        marginal_vars = np.diag(np.array(input_distr.getCovariance()))
        marginal_stds = np.sqrt(marginal_vars)
        Znp = (Xnp - marginal_esps) / marginal_stds

        new_margs = []
        for i in range(input_distr.getDimension()):
            marg_i = (input_distr.getMarginal(i) - marginal_esps[i]) / marginal_stds[i]
            new_margs.append(marg_i)

        new_input_distr = ot.ComposedDistribution(new_margs, input_distr.getCopula())

    indices = get_indices(Znp, subsets=subsets)

    hat_I = np.zeros(nb_esp)
    for i in range(nb_esp - 2):
        indices_i = indices[:, i]
        hat_I[i] = np.mean(Ynp[indices_i[:, 0]] * Ynp[indices_i[:, 1]])
    hat_I[-2] = np.mean(Ynp)
    hat_I[-1] = np.mean(Ynp**2)

    W = Ynp.reshape((-1, 1)) * np.ones((N, nb_esp))
    W[:, -1] = Ynp**2

    g_thetas = get_g_theta(Znp, W=W, indices=indices)

    alphas = kwargs.get("alphas", None)
    weights = kwargs.get("weights", np.ones(nb_esp))

    if isinstance(alphas, np.ndarray):
        alpha_star = alphas
        g_alpha_star = ot.Mixture(g_thetas, alpha_star)

    else:
        if alphas is None:
            g_mixture = g_thetas
            alpha0 = np.sqrt(weights) * hat_I

        elif alphas == "g_esp_var":
            g_mixture = g_thetas[-2:]
            alpha0 = (np.sqrt(weights) * hat_I)[-2:]

        elif alphas == "random_submix":
            # prob = (np.sqrt(weights) * hat_I)[:-2]
            # prob = np.sum(prob)
            rdn_ind = np.random.choice(range(nb_esp - 2), replace=False, size=10)
            g_mixture = [g_thetas[i] for i in rdn_ind] + g_thetas[-2:]
            alpha0 = (np.sqrt(weights) * hat_I)[np.append(rdn_ind, [-2, -1])]
        elif alphas in ("g_opt", "f_X"):
            # "g_opt": Gaussian approximation of the optimal IS density for E[Y].
            # "f_X": sample from the (possibly standardised) input distribution,
            # i.e. no importance sampling (used for the CV-only ablation).
            g_alpha_star = g_thetas[-2] if alphas == "g_opt" else new_input_distr
            return (
                g_thetas,
                g_alpha_star,
                hat_I,
                new_input_distr,
                marginal_esps,
                marginal_stds,
            )
        else:
            raise ValueError(
                f"Unknown alphas strategy '{alphas}'. Expected None, an array, "
                "'g_esp_var', 'random_submix', 'g_opt' or 'f_X'."
            )

        alpha0 = alpha0 / np.sum(alpha0)
        alpha_star = get_alpha_star(
            alpha0,
            weights,
            new_input_distr,
            g_thetas,
            new_input_distr,
            Znp,
            Ynp,
            hat_I,
            indices,
            subsets,
            g_mixture=g_mixture,
        )
        g_alpha_star = ot.Mixture(g_mixture, alpha_star)

    return g_thetas, g_alpha_star, hat_I, new_input_distr, marginal_esps, marginal_stds


def closed_csobol_ISCV_ranks(
    func,
    input_distr,
    N,
    g_thetas,
    g_alpha_star,
    beta_stars,
    subsets,
    marginal_esps=None,
    marginal_stds=None,
    **kwargs,
):
    X_final = g_alpha_star.getSample(N)
    X_final_np = np.array(X_final)
    if marginal_esps is not None:
        X_final_X = X_final * marginal_stds + marginal_esps
        Y_final = np.array(func(X_final_X)).flatten()
    else:
        Y_final = np.array(func(X_final)).flatten()

    indices = get_indices(X_final_np, subsets=subsets)

    if not kwargs.get("control_variates", True):
        # IS-only ablation: plain (self-paired) importance-sampling estimator,
        # without control variates.
        W = compute_weights(
            X_final_np,
            Y_final,
            input_distr,
            g_alpha_star,
            subsets=subsets,
        )
        extend_YfX = get_extend(indices, W)
        hat_I_final = np.mean(extend_YfX, axis=0)
        return hat_I_final, np.zeros_like(hat_I_final)

    W, Wc = compute_weights(
        X_final_np,
        Y_final,
        input_distr,
        g_alpha_star,
        contr_distrs=g_thetas,
        subsets=subsets,
    )
    extend_YfX, extend_hX = get_extend(indices, W, Wc)

    tol = kwargs.get("tol", 1e-15)

    _, nb_esp = extend_YfX.shape
    hat_I_final = np.zeros(nb_esp)
    betas = np.zeros(nb_esp)
    for j in range(nb_esp):

        def obj_function_j(x, j=j):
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
