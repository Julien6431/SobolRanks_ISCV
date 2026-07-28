from .base import BaseEstimator, Method
from .shapley_estimators import MC, MCkNN, ShapleyISCV
from .sobol_estimators import Saltelli, SobolISCV, SobolRanks

__all__ = [
    "MC",
    "BaseEstimator",
    "MCkNN",
    "Method",
    "Saltelli",
    "ShapleyISCV",
    "SobolISCV",
    "SobolRanks",
]

ESTIMATOR_REGISTRY = {
    "MC": MC,
    "MCkNN": MCkNN,
    "ShapleyISCV": ShapleyISCV,
    "Saltelli": Saltelli,
    "SobolISCV": SobolISCV,
    "SobolRanks": SobolRanks,
}
