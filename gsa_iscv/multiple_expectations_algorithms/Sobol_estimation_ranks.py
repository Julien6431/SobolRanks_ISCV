# import numpy as np
# import openturns as ot
# from ..utils.utils import (
#     get_g_theta,
#     get_beta_stars,
#     get_alpha_star,
# )
# from scipy.optimize import minimize


# def closed_sobol_MEaISCV_ranks(func, weights, input_distr, N_max=10**4):
#     N1 = N_max // 2
#     Nk = N1 // 5

#     # initialisation
#     dim = func.getInputDimension()
#     nb_esp = dim + 2

#     init_distr = input_distr

#     X = init_distr.getSample(Nk)
#     Xnp = np.array(X)
#     Y = np.array(func(X))

#     hat_I = np.zeros(nb_esp)
#     for i in range(dim):
#         indices_i = np.argsort(Xnp[:, i])
#         Yi = Y[indices_i]
#         hat_I[i] = 1 / (Nk - 1) * np.sum(Yi[:-1] * Yi[1:])
#     hat_I[dim] = np.mean(Y)
#     hat_I[dim + 1] = np.mean(Y**2)

#     alpha_star = np.sqrt(weights) * hat_I / np.sum(np.sqrt(weights) * hat_I)
#     beta_stars = hat_I

#     curr_var = np.inf

#     k = 1
#     N_eval = Nk
#     Nks = [Nk]

#     h = input_distr
#     aux_distrs = [h]
#     g_alphas = [h]

#     f_extend = np.ones((Nk - 1, dim + 2))
#     h_extend = np.ones((Nk - 1, dim + 2))

#     indices = np.argsort(Xnp, axis=0)
#     for i in range(dim):
#         indices_i = indices[:, i]
#         Yi = Y[indices_i]
#         f_extend[:, i] = (Yi[:-1] * Yi[1:]).flatten()

#     f_extend[:, dim] = Y[:-1].flatten()
#     f_extend[:, dim + 1] = (Y[:-1] ** 2).flatten()

#     while N_eval < N1:
#         # Cross-entropy: get theta
#         g_thetas = get_g_theta(X, f_extend, h_extend)

#         f_extend, h_extend, g_theta_extend = compute_extend_PDFs(
#             X, Y, input_distr, h, g_thetas
#         )

#         # Mixture: get alpha
#         alpha_star = get_alpha_star(
#             alpha_star,
#             weights,
#             f_extend,
#             h_extend,
#             g_theta_extend,
#             g_thetas,
#             X,
#             beta_stars,
#         )
#         g_alpha_star = ot.Mixture(g_thetas, alpha_star)

#         # Draw according to current mixture g_alpha
#         Xg = g_alpha_star.getSample(Nk)
#         X.add(Xg)
#         Yg = np.array(func(Xg))
#         Y = np.vstack((Y, Yg))

#         N_eval += Nk

#         # create new mixture, update of h
#         aux_distrs.append(g_alpha_star)
#         Nks.append(Nk)
#         h = ot.Mixture(aux_distrs, Nks)

#         f_extend, h_extend, g_theta_extend = compute_extend_PDFs(
#             X, Y, input_distr, h, g_thetas
#         )
#         fg_extend, g_alpha_extend, g_theta_extends = compute_extend_PDFs(
#             Xg, Yg, input_distr, g_alpha_star, g_thetas
#         )

#         # Control variates: get beta*
#         beta_stars = get_beta_stars(fg_extend, g_alpha_extend, g_theta_extends)

#         values = (fg_extend - beta_stars * g_theta_extends) / g_alpha_extend
#         new_var = np.var(values, axis=0, ddof=1)

#         if np.sum(weights * curr_var) / (N_max - (N_eval - Nk)) <= np.sum(
#             weights * new_var
#         ) / (N_max - N_eval):
#             g_alphas.append(g_alpha_star)
#             break

#         else:
#             curr_var = new_var
#             g_alphas.append(g_alpha_star)

#         k += 1

#     X_final = g_alpha_star.getSample(N_max - N_eval)
#     Y_final = np.array(func(X_final))

#     Yf_final, g_alpha_final, g_theta_final = compute_extend_PDFs(
#         X_final, Y_final, input_distr, g_alpha_star, g_thetas
#     )
#     values_final = (Yf_final - beta_stars * g_theta_final) / g_alpha_final

#     hat_I_final = np.mean(values_final, axis=0) + beta_stars

#     return hat_I_final
