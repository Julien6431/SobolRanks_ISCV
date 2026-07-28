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
        N_ref = kwargs.pop("N_ref_shapley", 100000)
        Nu_ref = kwargs.pop("Nu_ref_shapley", 10000)

        super().__init__(estimators, N, n_rep, test_case, **kwargs)

        if method is None:
            self.method = Method(kind="shapley")
        else:
            self.method = method if isinstance(method, Method) else Method(**method)

        X_ref = np.array(self.input_distr.getSample(N_ref))
        Y_ref = np.array(self.phi(X_ref)).flatten()
        ref_values = self._instantiate_estimator(
            MCkNN, X=X_ref, Y=Y_ref, Nu=Nu_ref
        ).get_indices()

        file_name = f"{self.pred_dir}/ref_values.npy"
        np.save(file_name, ref_values)
        log.info(f"Reference values saved to {file_name}")

    def run_experiment(self):
        for estimator in self.estimators:
            data = np.zeros((self.n_rep, self.test_case.dim))
            if estimator not in SHAPLEY_ESTIMATORS:
                raise ValueError(f"Unknown estimator: {estimator}")

            estimator_cls = SHAPLEY_ESTIMATORS[estimator]
            for n in tqdm(range(self.n_rep)):
                if estimator == "mc_knn":
                    X = np.array(self.input_distr.getSample(self.N))
                    Y = np.array(self.phi(X)).flatten()
                    data[n] = self._instantiate_estimator(
                        estimator_cls, X=X, Y=Y, **self.kwargs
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
