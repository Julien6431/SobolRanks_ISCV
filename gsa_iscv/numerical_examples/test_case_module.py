from datetime import UTC, datetime

import numpy as np

from .ot_helpers import make_ot_pf_functions
from .test_cases_examples import (
    cantilever_beam,
    exp_function,
    fire_spread,
    fire_spread_latent,
    gaussian_linear,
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
            elif self.name == "fire_spread_latent":
                rho = kwargs.get("rho", 0.0)
                self._case_metadata["rho"] = rho
                self.phi, self.input_distr = fire_spread_latent(rho=rho)
            elif self.name == "exp_function":
                dim = kwargs.get("dim", 10)
                self._case_metadata["dim"] = dim
                self.phi, self.input_distr = exp_function(dim)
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

    @property
    def metadata(self):
        """Parameters of the built-in case (dimension, coefficients, correlations)."""
        return self._case_metadata.copy()

    def get_phi(self):
        return self.phi

    def get_input_distr(self):
        return self.input_distr

    def get_ot_functions(self):
        return make_ot_pf_functions(self.phi, self.dim)
