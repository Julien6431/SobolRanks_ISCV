from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..numerical_examples.reference_indices import (
    load_reference_vector,
    split_reference,
)
from ..utils.plot_figures import (
    REFERENCE_KEY,
    make_panels,
    panel_figures,
    save_figure_pdf,
)
from ..utils_logger import get_pylogger

log = get_pylogger(__name__)


class BaseExperiment:
    def __init__(self, estimators, N, n_rep, test_case, reference_file=None, **kwargs):
        """``reference_file``: optional .npz of reference indices (a file name in
        numerical_examples/ref_values or a path) drawn on the figures."""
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
        self.reference_file = reference_file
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

    def _reference(self, dim):
        ref_file = self.pred_dir / f"{REFERENCE_KEY}.npy"
        if self.reference_file is not None:
            values = load_reference_vector(self.reference_file, self.method.kind)
            np.save(ref_file, values)
        elif ref_file.exists():
            values = np.load(ref_file)
        else:
            return None, None
        return split_reference(values, self.method.kind, dim)

    def save_fig(self):
        """Draw the article-style figures; predictions are already saved, so a
        drawing failure is logged instead of raised."""
        self.fig_dir = Path("figures")
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        try:
            dim = self.test_case.dim
            data = {
                estimator: np.load(self.pred_dir / f"{estimator}.npy")
                for estimator in self.estimators
            }
            reference, reference_total = self._reference(dim)
            panels = make_panels(
                self.method.kind, data, dim, reference, reference_total
            )
            for file_name, fig, _ in panel_figures(self.test_case.name, panels):
                save_figure_pdf(fig, self.fig_dir / file_name)
                plt.close(fig)
                log.info(f"Figure saved to {self.fig_dir / file_name}")
        except Exception:
            log.exception(
                "Figure drawing failed; redraw it from the saved predictions with "
                "scripts/figures/generate_run_figures.py"
            )
