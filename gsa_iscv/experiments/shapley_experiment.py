from pathlib import Path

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
    # MC kNN on inputs standardised with the theoretical marginal moments,
    # i.e. the same pre-processing as the IS-CV estimator.
    "mc_knn_std": MCkNN,
    "iscv_knn": ShapleyISCV,
    # IS-CV with the output centred on the pilot mean in the final estimation.
    "iscv_knn_centred": ShapleyISCV,
    # Ablations of IS-CV (same budget as iscv_knn):
    # CV only: sample from f_X, keep the learned control variates.
    "cv_knn": ShapleyISCV,
    # IS only: sample from the Gaussian approximation of g_opt, no CV.
    "is_knn": ShapleyISCV,
}

# Keyword arguments overriding the setup-level kwargs for a given estimator.
SHAPLEY_ESTIMATOR_KWARGS = {
    "iscv_knn_centred": {"centring": True},
    "cv_knn": {"alphas": "f_X", "control_variates": True},
    "is_knn": {"alphas": "g_opt", "control_variates": False},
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

            estimator_cls = SHAPLEY_ESTIMATORS[estimator]
            kwargs = {**self.kwargs, **SHAPLEY_ESTIMATOR_KWARGS.get(estimator, {})}
            if estimator == "mc_knn_std":
                kwargs.update(
                    standardisation=True,
                    marginal_esps=np.array(self.input_distr.getMean()),
                    marginal_stds=np.sqrt(
                        np.diag(np.array(self.input_distr.getCovariance()))
                    ),
                )
            partial_file = f"{self.pred_dir}/{estimator}.partial.npy"
            for n in tqdm(range(self.n_rep)):
                if estimator in ("mc_knn", "mc_knn_std"):
                    X = np.array(self.input_distr.getSample(2 * self.N))
                    Y = np.array(self.phi(X)).flatten()
                    data[n] = self._instantiate_estimator(
                        estimator_cls, X=X, Y=Y, **kwargs
                    ).get_indices()
                elif estimator == "mc":
                    Nv = self.N // 2
                    Nu_pf = int(Nv / (2**self.test_case.dim - 2) // 2)
                    if Nu_pf <= 0:
                        raise ValueError(
                            "N is too small for Shapley MC with this dimension: "
                            f"computed Nu={Nu_pf}. Increase N or disable estimator 'mc'."
                        )
                    data[n] = self._instantiate_estimator(
                        estimator_cls, N=Nv, Nu=Nu_pf, **kwargs
                    ).get_indices()
                else:
                    data[n] = self._instantiate_estimator(
                        estimator_cls, N=self.N, **kwargs
                    ).get_indices()
                # Repetitions done so far, to follow a long run.
                np.save(partial_file, data[: n + 1])

            log.info(f"Estimator {estimator} successfully done!")
            file_name = f"{self.pred_dir}/{estimator}.npy"
            np.save(file_name, data)
            Path(partial_file).unlink(missing_ok=True)
            log.info(f"Data saved to {file_name}.")

            pd_data = pd.DataFrame(
                data,
                columns=[f"Shap{i}" for i in range(1, self.test_case.dim + 1)],
            )
            summary = pd_data.describe()
            pd_to_save = summary.loc[["mean", "std"]]
            pd_to_save.to_csv(f"{self.metrics_dir}/{estimator}.csv")
            log.info(f"Statistics on repetitions: \n{pd_to_save.to_markdown()}")
