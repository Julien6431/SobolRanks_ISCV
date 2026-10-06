from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass
class Method:
    kind: Literal["sobol_first", "sobol_total", "shapley"]
    subsets: str | list | None = None
    agg_proc: Literal["subsets", "rand_perm"] = "subsets"


class BaseEstimator:
    method: Method
    phi: Callable | None = None
    input_distr: object | None = None
    N: int = 0
    dim: int = 0
    supports_from_data: bool = False
    _fitted: bool = False
    _valid_method_kinds = {"sobol_first", "sobol_total", "shapley"}

    def __init__(self, phi, input_distr, N, method=None, **kwargs):
        self.method = method if isinstance(method, Method) else Method(**(method or {}))
        if self.method.kind not in self._valid_method_kinds:
            raise ValueError(f"Unknown method kind: {self.method.kind}")
        if N <= 0:
            raise ValueError("N must be positive")
        self.phi = phi
        self.input_distr = input_distr
        self.N = N
        self.dim = input_distr.getDimension()
        self.kwargs = kwargs
        self._fitted = False

    def fit(self):
        raise NotImplementedError

    def _require_fitted(self):
        if not self._fitted:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before use")

    @classmethod
    def from_data(cls, method, X, Y, **kwargs):
        raise NotImplementedError(
            f"{cls.__name__} does not support from_data(). "
            "Use the primary constructor with phi and input_distr."
        )

    def get_indices(self):
        raise NotImplementedError
