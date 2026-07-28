import numpy as np
import openturns as ot


def make_ot_pf_functions(phi, dim):
    """Build an OpenTURNS PythonFunction for pairwise function evaluations.

    This helper wraps the test-case phi function into an OpenTURNS-compatible
    PythonFunction with input dimension 2*dim and output dimension dim+2.
    """

    def pf_functions(x):
        xp = np.array(x)
        x1, x2 = xp[:dim], xp[dim:]
        res = []
        for i in range(dim):
            u_arr = np.array([i])
            com_u = np.delete(np.arange(dim), i)
            xu = np.zeros(dim)
            xu[u_arr] = x1[u_arr]
            xu[com_u] = x2[com_u]
            res.append(phi(x1)[0] * phi(xu)[0])
        res.append(phi(x1)[0])
        res.append(phi(x1)[0] ** 2)
        return res

    return ot.PythonFunction(2 * dim, dim + 2, pf_functions)
