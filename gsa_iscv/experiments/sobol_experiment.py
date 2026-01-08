from pathlib import Path
from .base import BaseExperiment
from ..methods import (
    SobolRanks,
    SobolSaltelli,
    SobolISCVRanks,
    SobolMEaISCV,
    SobolMEaISCVRanks,
)
import numpy as np
from tqdm import tqdm

from ..utils_logger import get_pylogger

log = get_pylogger(__name__)

SOBOL_ESTIMATORS = {
    "ranks": SobolRanks,
    "pick_freeze": SobolSaltelli,
    "iscv_ranks": SobolISCVRanks,
    "meaiscv": SobolMEaISCV,
    "meaiscv_ranks": SobolMEaISCVRanks,
}


class SobolExperiment(BaseExperiment):
    def __init__(self, estimators, N, n_rep, test_case, **kwargs):
        # self.estimators = estimators
        # self.N = N
        # self.n_rep = n_rep
        # self.test_case = test_case
        # self.phi = self.test_case.get_phi()
        # self.input_distr = self.test_case.get_input_distr()
        # self.kwargs = kwargs
        super().__init__(estimators, N, n_rep, test_case, **kwargs)

        # self.pred_dir = Path("predictions")
        # self.pred_dir.mkdir(parents=True, exist_ok=True)

        file_name = f"{self.pred_dir}/ref_values.npy"
        np.save(file_name, self.test_case.get_Sobol_refValues())

        log.info("Experiment instanciated")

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
