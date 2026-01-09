from pathlib import Path
import numpy as np

from ..utils.plot_figures import plot_boxplots
from ..utils_logger import get_pylogger

log = get_pylogger(__name__)


class BaseExperiment:
    def __init__(self, estimators, N, n_rep, test_case, **kwargs):
        self.estimators = estimators
        self.N = N
        self.n_rep = n_rep
        self.test_case = test_case
        self.phi = self.test_case.get_phi()
        self.input_distr = self.test_case.get_input_distr()
        self.kwargs = kwargs

        self.pred_dir = Path("predictions")
        self.pred_dir.mkdir(parents=True, exist_ok=True)

        # file_name = f"{self.pred_dir}/ref_values.npy"
        # np.save(file_name, self.test_case.get_Sobol_refValues())

        log.info("Experiment instanciated")

    def __call__(self):
        self.run_experiment()
        self.save_fig()

    def run_experiment(self):
        raise NotImplementedError("run_experiment not implemented")

    def save_fig(self):
        self.fig_dir = Path("figures")
        self.fig_dir.mkdir(parents=True, exist_ok=True)

        dict_data = {}
        dict_data["ref_values"] = np.load(f"{self.pred_dir}/ref_values.npy")
        for estimator in self.estimators:
            file_name = f"{self.pred_dir}/{estimator}.npy"
            dict_data[estimator] = np.load(file_name)
        fig, _ = plot_boxplots(dict_data)
        fig.savefig(
            f"{self.fig_dir}/{self.test_case.name}.pdf", bbox_inches="tight", dpi=700
        )
