from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..methods import Method, Saltelli, SobolRanks
from .ot_helpers import make_ot_pf_functions
from .test_cases_examples import cantilever_beam, gaussian_linear, sobol_function


class TestCaseLoader:
    def __init__(
        self,
        name: str = "cantilever_beam",
        phi=None,
        input_distr=None,
        N_ref=10**6,
        method_sobol="PF",
        **kwargs,
    ):
        self.default_ref_N = N_ref
        self.default_ref_method = method_sobol
        self._reference_values = None
        self._reference_method = None
        self._reference_N = None

        if phi is not None and input_distr is not None:
            self.phi = phi
            self.input_distr = input_distr
            self.name = name or str(datetime.now(UTC)).replace(" ", "_")
        else:
            self.name = name
            if self.name == "cantilever_beam":
                self.phi, self.input_distr = cantilever_beam()
            elif self.name == "gaussian_linear":
                self.phi, self.input_distr = gaussian_linear()
            elif "sobol_g" in self.name:
                if "a" in kwargs:
                    a = kwargs.get("a")
                elif "dim" in kwargs:
                    a = np.ones(kwargs.get("dim"))
                else:
                    a = np.ones(3)
                self.phi, self.input_distr = sobol_function(a)
            else:
                raise ValueError(
                    f"Unknown test case name '{self.name}'. Provide phi and input_distr for a custom case."
                )

        self.dim = self.input_distr.getDimension()

    @classmethod
    def cantilever_beam(cls, N_ref=10**6, method_sobol="PF"):
        return cls(name="cantilever_beam", N_ref=N_ref, method_sobol=method_sobol)

    @classmethod
    def gaussian_linear(cls, N_ref=10**6, method_sobol="PF"):
        return cls(name="gaussian_linear", N_ref=N_ref, method_sobol=method_sobol)

    @classmethod
    def sobol_g(cls, a=None, dim=None, N_ref=10**6, method_sobol="PF"):
        return cls(name="sobol_g", a=a, dim=dim, N_ref=N_ref, method_sobol=method_sobol)

    @classmethod
    def custom(cls, phi, input_distr, name=None, N_ref=10**6, method_sobol="PF"):
        return cls(
            name=name or str(datetime.now(UTC)).replace(" ", "_"),
            phi=phi,
            input_distr=input_distr,
            N_ref=N_ref,
            method_sobol=method_sobol,
        )

    def _ref_values_path(self, N):
        base = Path(__file__).resolve()
        return base.parent / "ref_values" / f"{self.name}_sobol_{N}.npy"

    def compute_reference_values(self, N, method, compute_exp=True, save=True):
        if method == "ranks":
            X = self.input_distr.getSample(N)
            Y = self.phi(X)
            method_obj = Method(kind="sobol_first")
            self._reference_values = SobolRanks.from_data(
                method_obj, X, Y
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
            method_obj = Method(kind="sobol_first")
            self._reference_values = Saltelli(
                self.phi, self.input_distr, N, method=method_obj
            ).get_indices()
        else:
            raise ValueError(f"Unknown reference method: {method}")

        self._reference_N = N
        self._reference_method = method
        if save:
            path = self._ref_values_path(N)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self._reference_values)

    def load_reference_values(self, N=None, method=None):
        N = N if N is not None else self.default_ref_N
        method = method if method is not None else self.default_ref_method
        path = self._ref_values_path(N)
        if path.exists():
            self._reference_values = np.load(path)
            self._reference_N = N
            self._reference_method = method
            return self._reference_values
        return None

    def get_Sobol_refValues(self, N=None, method=None, compute_exp=False):
        N = N if N is not None else self.default_ref_N
        method = method if method is not None else self.default_ref_method
        if (
            self._reference_values is None
            or self._reference_N != N
            or self._reference_method != method
        ):
            loaded = self.load_reference_values(N=N, method=method)
            if loaded is None:
                self.compute_reference_values(
                    N=N, method=method, compute_exp=compute_exp
                )
        return self._reference_values

    def get_phi(self):
        return self.phi

    def get_input_distr(self):
        return self.input_distr

    def get_ot_functions(self):
        return make_ot_pf_functions(self.phi, self.dim)
