import numpy as np
import pandas as pd
from tqdm import tqdm

from ..methods import Method, Saltelli, SobolISCV, SobolRanks, SobolRanksOptIS
from ..utils_logger import get_pylogger
from .base import BaseExperiment

log = get_pylogger(__name__)

SOBOL_ESTIMATORS = {
    "ranks": SobolRanks,
    "pick_freeze": Saltelli,
    "iscv_ranks": SobolISCV,
    # Ablations of IS-CV (same budget as iscv_ranks):
    # CV only: sample from f_X, keep the learned control variates.
    "cv_ranks": SobolISCV,
    # IS only: sample from the Gaussian approximation of g_opt, no CV.
    "is_ranks": SobolISCV,
    # One optimal IS density per Pick-Freeze expectation E[Y Y^i].
    "optis_ranks": SobolRanksOptIS,
}

# Keyword arguments overriding the setup-level kwargs for a given estimator.
SOBOL_ESTIMATOR_KWARGS = {
    "cv_ranks": {"alphas": "f_X", "control_variates": True},
    "is_ranks": {"alphas": "g_opt", "control_variates": False},
}


class SobolExperiment(BaseExperiment):
    def __init__(self, estimators, N, n_rep, test_case, method=None, **kwargs):
        super().__init__(estimators, N, n_rep, test_case, **kwargs)
        if method is None:
            self.method = Method(kind="sobol_first")
        else:
            self.method = method if isinstance(method, Method) else Method(**method)

    def run_experiment(self):
        for estimator in self.estimators:
            if estimator not in SOBOL_ESTIMATORS:
                raise ValueError(f"Unknown estimator: {estimator}")

            estimator_cls = SOBOL_ESTIMATORS[estimator]
            kwargs = {**self.kwargs, **SOBOL_ESTIMATOR_KWARGS.get(estimator, {})}
            rows = []
            if estimator == "ranks":
                for _ in tqdm(range(self.n_rep)):
                    X = self.input_distr.getSample(2 * self.N)
                    Y = self.phi(X)
                    rows.append(
                        self._instantiate_estimator(
                            estimator_cls, X=X, Y=Y, **kwargs
                        ).get_indices()
                    )
            else:
                if estimator == "pick_freeze":
                    if self.method.kind == "sobol_total":
                        N = 2 * self.N // (self.test_case.dim + 2)
                    else:
                        N = 2 * self.N // (self.test_case.dim + 1)
                    if N <= 0:
                        raise ValueError(
                            "N is too small for pick_freeze with this dimension: "
                            f"computed Saltelli N={N}. Increase N."
                        )
                elif estimator == "optis_ranks":
                    # N is its total budget: same 2N as ranks and iscv_ranks.
                    N = 2 * self.N
                else:
                    N = self.N
                for _ in tqdm(range(self.n_rep)):
                    rows.append(
                        self._instantiate_estimator(
                            estimator_cls, N=N, **kwargs
                        ).get_indices()
                    )

            data = np.array(rows)
            n_cols = data.shape[1]

            log.info(f"Estimator {estimator} successfully done!")
            file_name = f"{self.pred_dir}/{estimator}.npy"
            np.save(file_name, data)
            log.info(f"Data saved to {file_name}.")

            dim = self.test_case.dim
            if n_cols == dim:
                columns = [f"S{i}" for i in range(1, dim + 1)]
            elif n_cols == 2 * dim:
                columns = [f"S{i}" for i in range(1, dim + 1)] + [
                    f"ST{i}" for i in range(1, dim + 1)
                ]
            else:
                columns = [f"col{i}" for i in range(1, n_cols + 1)]

            pd_data = pd.DataFrame(data, columns=columns)
            summary = pd_data.describe()
            pd_to_save = summary.loc[["mean", "std"]]
            pd_to_save.to_csv(f"{self.metrics_dir}/{estimator}.csv")
            log.info(f"Statistics on repetitions: \n{pd_to_save.to_markdown()}")
