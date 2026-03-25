from .base import BaseExperiment
from ..methods import (
    SobolRanks,
    SobolSaltelli,
    SobolISCVRanks,
    SobolMEaISCV,
    # SobolMEaISCVRanks,
)
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..utils_logger import get_pylogger


log = get_pylogger(__name__)

SOBOL_ESTIMATORS = {
    "ranks": SobolRanks,
    "pick_freeze": SobolSaltelli,
    "iscv_ranks": SobolISCVRanks,
    "meaiscv": SobolMEaISCV,
    # "meaiscv_ranks": SobolMEaISCVRanks,
}


class SobolExperiment(BaseExperiment):
    def __init__(self, estimators, N, n_rep, test_case, **kwargs):
        super().__init__(estimators, N, n_rep, test_case, **kwargs)
        file_name = f"{self.pred_dir}/ref_values.npy"
        np.save(file_name, self.test_case.get_Sobol_refValues())

    def run_experiment(self):
        for estimator in self.estimators:
            data = np.zeros((self.n_rep, self.test_case.dim))
            if estimator == "ranks":
                for n in tqdm(range(self.n_rep)):
                    X = self.input_distr.getSample(self.N)
                    Y = self.phi(X)
                    data[n] = SobolRanks(X, Y).get_indices()
            else:
                for n in tqdm(range(self.n_rep)):
                    data[n] = SOBOL_ESTIMATORS[estimator](
                        self.phi, self.input_distr, self.N, **self.kwargs
                    ).get_indices()

            log.info(f"Estimator {estimator} successfully done!")
            file_name = f"{self.pred_dir}/{estimator}.npy"
            np.save(file_name, data)
            log.info(f"Data saved to {file_name}.")
            pd_data = pd.DataFrame(
                data, columns=[f"S{i}" for i in range(1, self.test_case.dim + 1)]
            )
            summary = pd_data.describe()
            pd_to_save = summary.loc[["mean", "std"]]
            pd_to_save.to_csv(f"{self.metrics_dir}/{estimator}.csv")
            log.info(f"Statistics on repetitions: \n{pd_to_save.to_markdown()}")
