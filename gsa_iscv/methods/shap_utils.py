import numpy as np
from sklearn.neighbors import NearestNeighbors


def csobol_PF_gd(u, X, Y, Nu=None):
    N, _ = X.shape
    if Nu is None:
        Nu = N

    indices = np.random.choice(range(N), replace=True, size=Nu)
    nbrs = NearestNeighbors(n_neighbors=2, algorithm="ball_tree").fit(X[:, u])
    _, knn_indices = nbrs.kneighbors(X[:, u][indices])

    Y_knn = Y[knn_indices]
    PF = np.prod(Y_knn, axis=1)

    return np.mean(PF)


def csobol_PF(u, phi, input_distr, Nu):
    dim = input_distr.getDimension()
    com_u = np.delete(np.arange(dim), u)

    mean_f = np.array(input_distr.getMean())
    cov_f = np.array(input_distr.getCovariance())

    cov_matrix_P_pi_j = cov_f[np.ix_(u, u)]
    inv_cov_matrix_P_pi_j = np.linalg.inv(cov_matrix_P_pi_j)
    cov_matrix_com_P_pi_j = cov_f[np.ix_(com_u, com_u)]
    cross_cov_matrix = cov_f[np.ix_(com_u, u)]

    sample_No = np.random.multivariate_normal(
        mean_f[list(u)], cov_matrix_P_pi_j, size=Nu
    )
    cond_cov_matrix = (
        cov_matrix_com_P_pi_j
        - cross_cov_matrix @ inv_cov_matrix_P_pi_j @ cross_cov_matrix.T
    )

    Y_lh = np.zeros((Nu, 2))

    for n in range(Nu):
        cond_mean = mean_f[com_u] + cross_cov_matrix @ inv_cov_matrix_P_pi_j @ (
            sample_No[n] - mean_f[list(u)]
        )
        sample_Ni = np.random.multivariate_normal(cond_mean, cond_cov_matrix, size=2)

        for h in range(2):
            new_input = np.zeros(dim)
            new_input[list(u)] = sample_No[n]
            new_input[list(com_u)] = sample_Ni[h]

            Y_lh[n, h] = phi(new_input)[0]

    PF = np.prod(Y_lh, axis=1)
    return np.mean(PF)
