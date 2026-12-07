import numpy as np
import openturns as ot
from scipy.spatial import cKDTree
from scipy.special import ndtr


def csobol_PF_gd(u, X, Y, Nu=None):
    N, _ = X.shape
    if Nu is None:
        Nu = N

    indices = np.random.choice(range(N), replace=True, size=Nu)
    # Exact 2 nearest neighbours of each point (itself included), on all cores.
    _, knn_indices = cKDTree(X[:, u]).query(X[:, u][indices], k=2, workers=-1)

    Y_knn = Y[knn_indices]
    PF = np.prod(Y_knn, axis=1)

    return np.mean(PF)


def gaussian_copula_correlation(input_distr):
    """Correlation matrix of the Gaussian copula of ``input_distr``.

    Independent copulas give the identity. Other copula families are not
    supported by the conditional sampler below.
    """
    dim = input_distr.getDimension()
    copula = input_distr.getCopula()
    if copula.hasIndependentCopula():
        return np.eye(dim)
    if copula.getImplementation().getClassName() == "NormalCopula":
        return np.array(copula.getShapeMatrix())
    raise NotImplementedError(
        "Conditional sampling requires an independent or Gaussian copula, got "
        f"{copula.getImplementation().getClassName()}."
    )


def _gaussian_to_inputs(Z, input_distr):
    """Map latent N(0, R) coordinates to the inputs: X_i = F_i^{-1}(Phi(Z_i))."""
    X = np.empty_like(Z)
    for i in range(Z.shape[1]):
        marginal = input_distr.getMarginal(i)
        probabilities = ot.Point(ndtr(Z[:, i]))
        X[:, i] = np.array(marginal.computeQuantile(probabilities)).ravel()
    return X


def csobol_PF(u, phi, input_distr, Nu):
    """Pick-freeze estimate of E[E[Y | X_u]^2] with exact conditional sampling.

    The inputs are written as X_i = F_i^{-1}(Phi(Z_i)) with Z ~ N(0, R), R the
    correlation of the Gaussian copula. Conditioning on X_u is conditioning on
    Z_u, so X_{-u} | X_u is drawn exactly from the Gaussian conditional of
    Z_{-u} | Z_u, whatever the marginal distributions.
    """
    u = list(u)
    dim = input_distr.getDimension()
    com_u = [i for i in range(dim) if i not in u]
    R = gaussian_copula_correlation(input_distr)

    R_uu = R[np.ix_(u, u)]
    R_cu = R[np.ix_(com_u, u)]
    R_cc = R[np.ix_(com_u, com_u)]
    regression = R_cu @ np.linalg.inv(R_uu)
    cond_cov = R_cc - regression @ R_cu.T

    Z_u = np.random.multivariate_normal(np.zeros(len(u)), R_uu, size=Nu)
    cond_mean = Z_u @ regression.T
    noise = np.random.multivariate_normal(
        np.zeros(len(com_u)), cond_cov, size=(Nu, 2)
    )

    Z = np.empty((Nu, 2, dim))
    Z[:, :, u] = Z_u[:, None, :]
    Z[:, :, com_u] = cond_mean[:, None, :] + noise

    X = _gaussian_to_inputs(Z.reshape(-1, dim), input_distr)
    Y = np.array(phi(X)).reshape(Nu, 2)
    return np.mean(np.prod(Y, axis=1))
