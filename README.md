# Variance-based Global Sensitivity Analysis (GSA) with IS-CV

This repository contains code and data for variance-based global sensitivity analysis using:
- Importance sampling (IS)
- Control variates (CV)
- Sobol indices and Shapley value estimation

The implementation supports test cases, Monte Carlo estimators, and experiment automation.

## 🚀 Quick Start

```bash
git clone https://github.com/Julien6431/SobolRanks_ISCV.git
cd SobolRanks_ISCV
pip install -e .
```

## � Environment Setup (uv)

If you use `uv` for environment management, run:

```bash
cd path/to/SobolRanks_ISCV
uv sync
uv run -m gsa_iscv.main
```

This ensures your dependencies are synced with the project manifest and the experiment runs in the same environment.

## �🧪 Available Experiment Configurations

Config files are under `gsa_iscv/conf/`:
- `config.yaml` (main configuration)
- `experiment/sobol.yaml` (Sobol-specific settings)
- `hydra/default.yaml`, `paths/default.yaml` (Hydra configuration)

## 🎯 Core API Usage

```python
from gsa_iscv.methods import Method, ShapleyISCV, SobolISCV
from gsa_iscv.numerical_examples import TestCaseLoader

N = 10_000

test_case = TestCaseLoader(name="cantilever_beam")
phi = test_case.get_phi()
input_distr = test_case.get_input_distr()

# Shapley indices via IS + CV
shapley = ShapleyISCV(phi, input_distr, N, alphas="g_esp_var")
shap_indices = shapley.get_indices()

# Sobol indices via IS + CV
sobol = SobolISCV(phi, input_distr, N, method=Method(kind="sobol_total"))
sobol_indices = sobol.get_indices()

print("Shapley:", shap_indices)
print("Sobol:", sobol_indices)
```

## 🧾 Run Experiments

### Default experiment

```bash
uv run -m gsa_iscv.main
```

### Sobol experiment

```bash
uv run -m gsa_iscv.main experiment=sobol/sobol_g N=20000 n_rep=10
```

### Shapley experiment

```bash
uv run -m gsa_iscv.main experiment=shapley/sobol_g N=20000 n_rep=10
```

### Override config with command line

`gsa_iscv.main` is configured with Hydra. Use overrides like:

```bash
uv run -m gsa_iscv.main experiment=sobol/sobol_g N=20000
```

> Confirm the exact key structure from `gsa_iscv/conf/config.yaml` and `gsa_iscv/conf/experiment/sobol.yaml`.

## 📁 Project Structure

- `gsa_iscv/main.py` : entrypoint for experiments
- `gsa_iscv/experiments/` : experiment orchestration classes
- `gsa_iscv/methods/` : estimator implementations
- `gsa_iscv/multiple_expectations_algorithms/` : algorithm frameworks (aISCV, csobol, etc.)
- `gsa_iscv/numerical_examples/` : test functions and reference values
- `gsa_iscv/utils/` : utilities (plotting, logger)

## ✅ Testing

No dedicated tests are included in the repo currently. Use manual run scripts from `notebooks/`:
- `notebooks/cantilever_beam_sobol.py`
- `notebooks/test.py`

## 🛠️ Development Notes

- Implementation is adapted to the paper style; all estimators return indices (`get_indices()`) and optionally ranks.
- Results saving is under `/logs/...` (figures, metrics, predictions)

## 📜 License

Please refer to the original repo license (not provided in this state). Add `LICENSE` for open-source reuse.
