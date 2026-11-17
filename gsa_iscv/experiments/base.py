from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..utils.plot_figures import plot_boxplots
from ..utils_logger import get_pylogger

log = get_pylogger(__name__)


class BaseExperiment:
    figure_methods = None
    figure_xlabel_template = "$S_{{{i}}}$"

    def __init__(self, estimators, N, n_rep, test_case, **kwargs):
        if N <= 0:
            raise ValueError("N must be positive")
        if n_rep <= 0:
            raise ValueError("n_rep must be positive")
        self.estimators = estimators
        self.N = N
        self.n_rep = n_rep
        self.test_case = test_case
        self.phi = self.test_case.get_phi()
        self.input_distr = self.test_case.get_input_distr()
        self.kwargs = kwargs

        self.pred_dir = Path("predictions")
        self.pred_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_dir = Path("metrics")
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        log.info("Experiment instantiated")

    def __call__(self):
        self.run_experiment()
        self.save_fig()

    def _instantiate_estimator(self, estimator_cls, N=None, X=None, Y=None, **kwargs):
        if N is None:
            N = self.N
        if (
            X is not None
            and Y is not None
            and getattr(estimator_cls, "supports_from_data", False)
        ):
            return estimator_cls.from_data(self.method, X, Y, **kwargs)
        estimator = estimator_cls(
            self.phi, self.input_distr, N, method=self.method, fit=False, **kwargs
        )
        return estimator.fit()

    def run_experiment(self):
        raise NotImplementedError("run_experiment not implemented")

    def save_fig(self):
        self.fig_dir = Path("figures")
        self.fig_dir.mkdir(parents=True, exist_ok=True)

        dim = self.test_case.dim
        first_order_data = {}
        total_order_data = {}

        for estimator in self.estimators:
            data = np.load(self.pred_dir / f"{estimator}.npy")
            if data.shape[1] == 2 * dim:
                first_order_data[estimator] = data[:, :dim]
                total_order_data[estimator] = data[:, dim:]
            else:
                first_order_data[estimator] = data

        ref_file = self.pred_dir / "ref_values.npy"
        if ref_file.exists():
            first_order_data["ref_values"] = np.load(ref_file)

        self._save_boxplots(
            first_order_data, self.figure_xlabel_template, "first_order"
        )
        self._save_boxplots(total_order_data, "$S_{{{i}}}^T$", "total_order")

    def _save_boxplots(self, data, xlabel_template, suffix):
        if not data:
            return
        fig, _ = plot_boxplots(
            data, methods=self.figure_methods, xlabel_template=xlabel_template
        )
        fig.savefig(
            self.fig_dir / f"{self.test_case.name}_{suffix}.pdf",
            bbox_inches="tight",
            dpi=700,
        )
        plt.close(fig)
