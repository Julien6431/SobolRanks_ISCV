# Variance-Based Global Sensitivity Analysis with IS-CV

This repository contains Python code for variance-based global sensitivity analysis using:

- Sobol indices
- Shapley effects
- Importance sampling (IS)
- Control variates (CV)
- Rank-based and nearest-neighbour estimators

The project provides numerical test cases, estimator implementations, and Hydra-based experiment automation.

## Installation

The recommended environment manager is `uv`.

```bash
git clone https://github.com/Julien6431/SobolRanks_ISCV.git
cd SobolRanks_ISCV
uv sync
```

Run the default experiment with:

```bash
uv run -m gsa_iscv.main
```

The default experiment is currently:

- test case: `cantilever_beam`
- experiment: Sobol
- order: first-order
- estimators: `pick_freeze`, `iscv_ranks`
- `N=10000`
- `n_rep=100`
- `seed=42`

Outputs are written under `logs/<run>/`.

## Experiment Commands

### Sobol First-Order Indices

```bash
uv run -m gsa_iscv.main experiment=sobol/cantilever_beam setup.method.kind=sobol_first
```

### Sobol Total-Order Indices

For total-order Sobol indices, use only estimators that support total-order indices:

```bash
uv run -m gsa_iscv.main experiment=sobol/cantilever_beam setup.method.kind=sobol_total 'setup.estimators=[pick_freeze,iscv_ranks]'
```

The output columns are:

```text
S1, ..., Sd, ST1, ..., STd
```

### Shapley Effects

```bash
uv run -m gsa_iscv.main experiment=shapley/cantilever_beam
```

Run only the IS-CV Shapley estimator:

```bash
uv run -m gsa_iscv.main experiment=shapley/cantilever_beam 'setup.estimators=[iscv_knn]'
```

### Quick Diagnostic Runs

Use smaller values of `N` and `n_rep` for fast checks:

```bash
uv run -m gsa_iscv.main experiment=sobol/cantilever_beam N=1000 n_rep=5
```

```bash
uv run -m gsa_iscv.main experiment=shapley/cantilever_beam 'setup.estimators=[iscv_knn]' N=1000 n_rep=5
```

## Test Cases

Available test-case configs are under `gsa_iscv/conf/test_case/`:

- `cantilever_beam`
- `sobol_g`
- `exp_function`
- `genz`
- `fire_spread`

Use a test case through the experiment config, for example:

```bash
uv run -m gsa_iscv.main experiment=sobol/exp_function
```

### Sobol-G Dimension Override

The Sobol-G test case accepts a dimension override:

```bash
uv run -m gsa_iscv.main experiment=sobol/sobol_g test_case.dim=6
```

Explicit Sobol-G coefficients can also be provided. In that case, the dimension is inferred from the length of `a`:

```bash
uv run -m gsa_iscv.main experiment=sobol/sobol_g 'test_case.a=[1,1,1,1,1,1]'
```

## Configuration Overview

Hydra configs are stored under `gsa_iscv/conf/`.

Main config:

```text
gsa_iscv/conf/config.yaml
```

Experiment configs:

```text
gsa_iscv/conf/experiment/sobol/*.yaml
gsa_iscv/conf/experiment/shapley/*.yaml
```

Setup configs:

```text
gsa_iscv/conf/setup/sobol.yaml
gsa_iscv/conf/setup/shapley.yaml
```

Useful overrides:

```bash
N=20000
n_rep=50
seed=123
setup.method.kind=sobol_total
'setup.estimators=[iscv_ranks]'
test_case.dim=6
setup.alphas=g_opt
```

## Alpha Strategies

The IS-CV estimators build an auxiliary sampling distribution. The `setup.alphas` option controls the alpha strategy.

Current strategies include:

- `null`: use all control densities and optimize all mixture weights.
- `g_esp_var`: use only the densities associated with `E[Y]` and `E[Y^2]`, then optimize their weights.
- `g_opt`: use only the Gaussian approximation of the optimal density for `E[Y]`, with no alpha optimization.
- `random_submix`: experimental random subset of control densities plus `E[Y]` and `E[Y^2]`.

Current defaults:

- Sobol: `alphas: g_esp_var`
- Shapley: `alphas: g_opt`

Example:

```bash
uv run -m gsa_iscv.main experiment=sobol/cantilever_beam setup.alphas=g_opt
```

## Outputs

Each Hydra run writes outputs under:

```text
logs/<run>/
```

Typical contents:

- `.hydra/config.yaml`: resolved run configuration
- `main.log`: run log
- `predictions/*.npy`: raw repeated estimator outputs
- `metrics/*.csv`: empirical mean and standard deviation
- `figures/*.pdf`: boxplots

## Core API Example

```python
from gsa_iscv.methods import Method, SobolISCV
from gsa_iscv.numerical_examples import TestCaseLoader

N = 10_000

test_case = TestCaseLoader(name="cantilever_beam")
phi = test_case.get_phi()
input_distr = test_case.get_input_distr()

estimator = SobolISCV(
    phi,
    input_distr,
    N,
    method=Method(kind="sobol_first"),
    alphas="g_esp_var",
)

indices = estimator.get_indices()
print(indices)
```

## Testing

Run all tests:

```bash
uv run pytest
```

Run only fast tests:

```bash
uv run pytest -m "not slow"
```

Some estimator tests are marked as `slow` because they perform numerical sampling or optimization.

## Project Structure

```text
gsa_iscv/main.py                         experiment entry point
gsa_iscv/conf/                           Hydra configuration
gsa_iscv/experiments/                    experiment orchestration
gsa_iscv/methods/                        estimator classes
gsa_iscv/multiple_expectations_algorithms/ IS-CV algorithms
gsa_iscv/numerical_examples/             test cases
gsa_iscv/utils/                          plotting utilities
tests/                                   public API and regression tests
```

## Notes

- `setup.method.kind=sobol_total` computes both first-order and total-order indices for estimators that support total-order output.
- The OpenTURNS rank-based Sobol estimator supports first-order indices only.
- Total-order IS-CV experiments can be slow because they involve nearest-neighbour searches, OpenTURNS PDF evaluations, and optimization steps.
- Results in `logs/` are ignored by Git.

## License

No license file is currently provided.
