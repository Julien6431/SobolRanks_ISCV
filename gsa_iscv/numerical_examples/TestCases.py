from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import openturns as ot

from ..methods import Method, Saltelli, SobolRanks
from .test_cases import cantilever_beam, gaussian_linear, sobol_function


class TestCase:
    def __init__(self, N_ref=10**6, method_sobol="PF", **kwargs):
        self.name = kwargs.get("name", "cantilever_beam")
        if self.name not in ["cantilever_beam", "sobol_g", "gaussian_linear"]:
            phi = kwargs.get("phi")
            input_distr = kwargs.get("input_distr")
            self.name = str(datetime.now(UTC)).replace(" ", "_")

            self.phi = phi
            self.input_distr = input_distr

        else:
            if self.name == "cantilever_beam":
                phi, input_distr = cantilever_beam()

            elif self.name == "gaussian_linear":
                phi, input_distr = gaussian_linear()

            elif "sobol_g" in self.name:
                if "dim" in kwargs:
                    dim = kwargs.get("dim")
                    a = np.ones(dim)
                elif "a" in kwargs:
                    a = kwargs.get("a")
                else:
                    a = np.ones(3)
                phi, input_distr = sobol_function(a)
            self.phi = phi
            self.input_distr = input_distr

        self.dim = input_distr.getDimension()

        base = Path(__file__).resolve()
        file_ref_values = Path(
            f"{base.parent}/ref_values/{self.name}_sobol_{N_ref}.npy"
        )
        if file_ref_values.exists():
            self.FirstOrderSobolIndices = np.load(file_ref_values)
        else:
            self.compute_reference_values(N=N_ref, method=method_sobol)

    def compute_reference_values(self, N, method, compute_exp=True):
        if method == "ranks":
            X = self.input_distr.getSample(N)
            Y = self.phi(X)
            method = Method(kind="sobol_first")
            self.FirstOrderSobolIndices = SobolRanks.from_data(
                method, X, Y
            ).get_indices()
            if compute_exp:
                self.expectations = []
                Ynp = np.array(Y)
                Xnp = np.array(X)
                indices = np.argsort(Xnp, axis=0)
                for i in range(self.dim):
                    Yi = Ynp[indices[:, i]]
                    self.expectations.append(np.mean(Yi[:-1] * Yi[1:]))
                self.expectations.append(np.mean(Ynp))
                self.expectations.append(np.mean(Ynp**2))

        elif method == "PF":
            method = Method(kind="sobol_first")
            self.FirstOrderSobolIndices = Saltelli(
                self.phi, self.input_distr, N, method=method
            ).get_indices()

    def get_Sobol_refValues(self):
        return self.FirstOrderSobolIndices

    def get_phi(self):
        return self.phi

    def get_input_distr(self):
        return self.input_distr

    def get_ot_functions(self):
        def pf_functions(x):
            xp = np.array(x)
            x1, x2 = xp[: self.dim], xp[self.dim :]
            res = []
            for i in range(self.dim):
                u_arr = np.array([i])
                com_u = np.delete(np.arange(self.dim), i)
                xu = np.zeros(self.dim)
                xu[u_arr] = x1[u_arr]
                xu[com_u] = x2[com_u]
                res.append(self.phi(x1)[0] * self.phi(xu)[0])
            res.append(self.phi(x1)[0])
            res.append(self.phi(x1)[0] ** 2)
            return res

        return ot.PythonFunction(2 * self.dim, self.dim + 2, pf_functions)
