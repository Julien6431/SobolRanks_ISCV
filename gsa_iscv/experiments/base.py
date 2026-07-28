from pathlib import Path
import csv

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

        self.metrics_dir = Path("metrics")
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.phi_call_counts = {}
        self._current_estimator = None

        log.info("Experiment instanciated")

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
        return estimator_cls(
            self.phi, self.input_distr, N, method=self.method, **kwargs
        )

    def _phi(self, X):
        if self._current_estimator is not None:
            self.phi_call_counts[self._current_estimator] = (
                self.phi_call_counts.get(self._current_estimator, 0) + 1
            )
        return self.phi(X)

    def run_experiment(self):
        raise NotImplementedError("run_experiment not implemented")

    def save_fig(self):
        self.fig_dir = Path("figures")
        self.fig_dir.mkdir(parents=True, exist_ok=True)

        ref_file = self.pred_dir / "ref_values.npy"
        ref_values = None
        if ref_file.exists():
            ref_values = np.load(ref_file)

        dim = self.test_case.dim
        first_order_data = {}
        total_order_data = {}

        for estimator in self.estimators:
            data = np.load(f"{self.pred_dir}/{estimator}.npy")
            n_cols = data.shape[1]

            if n_cols == dim:
                first_order_data[estimator] = data
            elif n_cols == 2 * dim:
                first_order_data[estimator] = data[:, :dim]
                total_order_data[estimator] = data[:, dim:]
            else:
                first_order_data[estimator] = data

        if ref_values is not None:
            first_order_data["ref_values"] = ref_values

        if len(first_order_data) > 0:
            fig, _ = plot_boxplots(first_order_data)
            fig.savefig(
                f"{self.fig_dir}/{self.test_case.name}_first_order.pdf",
                bbox_inches="tight",
                dpi=700,
            )

        if len(total_order_data) > 0:
            fig, _ = plot_boxplots(total_order_data)
            fig.savefig(
                f"{self.fig_dir}/{self.test_case.name}_total_order.pdf",
                bbox_inches="tight",
                dpi=700,
            )

        phi_counts_path = self.metrics_dir / "phi_call_counts.csv"
        with phi_counts_path.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["estimator", "phi_call_count"])
            for estimator, count in self.phi_call_counts.items():
                writer.writerow([estimator, count])
