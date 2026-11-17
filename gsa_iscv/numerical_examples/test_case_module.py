from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..methods import Method, Saltelli, SobolRanks
from .ot_helpers import make_ot_pf_functions
from .test_cases_examples import (
    cantilever_beam,
    exp_function,
    fire_spread,
    gaussian_linear,
    genz_function,
    sobol_function,
)


class TestCaseLoader:
    def __init__(
        self,
        name: str = "cantilever_beam",
        phi=None,
        input_distr=None,
        **kwargs,
    ):
        self._reference_values = None
        self._reference_method = None
        self._reference_N = None
        self.default_ref_N = None
        self.default_ref_method = None
        self._reference_metadata = {}
        self._case_metadata = {}

        if phi is not None and input_distr is not None:
            self.phi = phi
            self.input_distr = input_distr
            self.name = name or str(datetime.now(UTC)).replace(" ", "_")
        else:
            self.name = name
            if self.name == "cantilever_beam":
                self.phi, self.input_distr = cantilever_beam()
            elif self.name == "cantilever_beam_corr":
                rhos = {
                    "rho_lx_ly": kwargs.get("rho_lx_ly", -0.55),
                    "rho_L_lx": kwargs.get("rho_L_lx", 0.45),
                    "rho_L_ly": kwargs.get("rho_L_ly", 0.45),
                }
                self._case_metadata.update(rhos)
                self.phi, self.input_distr = cantilever_beam(**rhos)
            elif self.name == "gaussian_linear":
                self.phi, self.input_distr = gaussian_linear()
            elif "sobol_g" in self.name:
                a = kwargs.get("a")
                if a is not None:
                    a = np.asarray(a)
                    self._case_metadata["a"] = a
                else:
                    dim = kwargs.get("dim", 3)
                    a = np.ones(dim)
                    self._case_metadata["dim"] = dim
                self.phi, self.input_distr = sobol_function(a)
            elif self.name == "fire_spread":
                rho = kwargs.get("rho", -0.8)
                self._case_metadata["rho"] = rho
                self.phi, self.input_distr = fire_spread(rho=rho)
            elif self.name == "exp_function":
                dim = kwargs.get("dim", 10)
                self._case_metadata["dim"] = dim
                self.phi, self.input_distr = exp_function(dim)
            elif self.name == "genz":
                dim = kwargs.get("dim", 10)
                self._case_metadata["dim"] = dim
                self.phi, self.input_distr = genz_function(dim)
            else:
                raise ValueError(
                    f"Unknown test case name '{self.name}'. Provide phi and input_distr for a custom case."
                )

        self.dim = self.input_distr.getDimension()

    @classmethod
    def cantilever_beam(cls):
        return cls(name="cantilever_beam")

    @classmethod
    def gaussian_linear(cls):
        return cls(name="gaussian_linear")

    @classmethod
    def sobol_g(cls, a=None, dim=None):
        return cls(name="sobol_g", a=a, dim=dim)

    @classmethod
    def fire_spread(cls, rho=None):
        return cls(name="fire_spread", rho=rho)

    @classmethod
    def custom(cls, phi, input_distr, name=None):
        return cls(
            name=name or str(datetime.now(UTC)).replace(" ", "_"),
            phi=phi,
            input_distr=input_distr,
        )

    def _ref_values_path(self, N):
        base = Path(__file__).resolve()
        return base.parent / "ref_values" / f"{self.name}_sobol_{N}.npz"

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
        self._reference_metadata = self._case_metadata.copy()
        if save:
            path = self._ref_values_path(N)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                values=self._reference_values,
                N=N,
                method=method,
                test_case=self.name,
                **self._case_metadata,
            )

    def load_reference_values(self, N=None, method=None):
        if N is None and self.default_ref_N is None:
            raise ValueError("N must be provided when no default reference N is set")
        if method is None and self.default_ref_method is None:
            raise ValueError(
                "method must be provided when no default reference method is set"
            )
        N = N if N is not None else self.default_ref_N
        method = method if method is not None else self.default_ref_method
        path = self._ref_values_path(N)
        if path.exists():
            data = np.load(path)
            self._reference_values = data["values"]
            self._reference_N = int(data["N"])
            self._reference_method = str(data["method"])
            self._reference_metadata = {
                key: data[key].tolist() if hasattr(data[key], "tolist") else data[key]
                for key in data.files
                if key not in ("values", "N", "method", "test_case")
            }
            return self._reference_values
        return None

    def get_Sobol_refValues(self, N=None, method=None, compute_exp=False):
        if N is None and self.default_ref_N is None:
            raise ValueError("N must be provided when no default reference N is set")
        if method is None and self.default_ref_method is None:
            raise ValueError(
                "method must be provided when no default reference method is set"
            )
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

    def get_reference_metadata(self):
        return self._reference_metadata.copy()

    def get_phi(self):
        return self.phi

    def get_input_distr(self):
        return self.input_distr

    def get_ot_functions(self):
        return make_ot_pf_functions(self.phi, self.dim)
