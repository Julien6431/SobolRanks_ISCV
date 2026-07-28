import numpy as np
import pandas as pd
from tqdm import tqdm

from ..methods import MC, MCkNN, Method, ShapleyISCV
from ..utils_logger import get_pylogger
from .base import BaseExperiment

log = get_pylogger(__name__)

SHAPLEY_ESTIMATORS = {
    "mc": MC,
    "mc_knn": MCkNN,
    "iscv_knn": ShapleyISCV,
}


class ShapleyExperiment(BaseExperiment):
    def __init__(self, estimators, N, n_rep, test_case, method=None, **kwargs):
        super().__init__(estimators, N, n_rep, test_case, **kwargs)

        if method is None:
            self.method = Method(kind="shapley")
        else:
            self.method = method if isinstance(method, Method) else Method(**method)

    def run_experiment(self):
        for estimator in self.estimators:
            data = np.zeros((self.n_rep, self.test_case.dim))
            if estimator not in SHAPLEY_ESTIMATORS:
                raise ValueError(f"Unknown estimator: {estimator}")

            self._current_estimator = estimator
            estimator_cls = SHAPLEY_ESTIMATORS[estimator]
            for n in tqdm(range(self.n_rep)):
                if estimator == "mc_knn":
                    X = np.array(self.input_distr.getSample(2 * self.N))
                    Y = np.array(self._phi(X)).flatten()
                    data[n] = self._instantiate_estimator(
                        estimator_cls, X=X, Y=Y, **self.kwargs
                    ).get_indices()
                elif estimator == "mc":
                    Nv = self.N // 2
                    Nu_pf = int(Nv / (2**self.test_case.dim - 2) // 2)
                    data[n] = self._instantiate_estimator(
                        estimator_cls, N=Nv, Nu=Nu_pf, **self.kwargs
                    ).get_indices()
                else:
                    data[n] = self._instantiate_estimator(
                        estimator_cls, N=self.N, **self.kwargs
                    ).get_indices()

            log.info(f"Estimator {estimator} successfully done!")
            file_name = f"{self.pred_dir}/{estimator}.npy"
            np.save(file_name, data)
            log.info(f"Data saved to {file_name}.")

            pd_data = pd.DataFrame(
                data,
                columns=[f"Shap{i}" for i in range(1, self.test_case.dim + 1)],
            )
            summary = pd_data.describe()
            pd_to_save = summary.loc[["mean", "std"]]
            pd_to_save.to_csv(f"{self.metrics_dir}/{estimator}.csv")
            log.info(f"Statistics on repetitions: \n{pd_to_save.to_markdown()}")
