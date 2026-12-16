# Variance-Based Global Sensitivity Analysis with IS-CV

This repository contains Python code for variance-based global sensitivity analysis using:

- Sobol indices
- Shapley effects
- Importance sampling (IS)
- Control variates (CV)
- Rank-based and nearest-neighbour estimators

The project provides numerical test cases, estimator implementations, and Hydra-based experiment automation.

It accompanies the article *Variance-reduced estimation of global sensitivity
indices from a common input-output sample using importance sampling and
control variates*, whose numerical experiments it reproduces (see
[Citation](#citation)).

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

### Correlated Cantilever Beam (Shapley)

Test case `cantilever_beam_corr`: the cross-section dimensions `l_X = w`,
`l_Y = t` and the length `L` are linked by a Gaussian copula with
`rho(l_X, l_Y) = -0.55` and `rho(L, l_X) = rho(L, l_Y) = 0.45`.
The experiment compares MC kNN and IS-CV kNN:

```bash
uv run -m gsa_iscv.main experiment=shapley/cantilever_beam_corr
```

The correlations can be overridden, e.g. `test_case.rho_lx_ly=-0.3`.
Reference Shapley effects (MC on the exact Gaussian latent space):

```bash
uv run python scripts/compute_reference_indices.py --test-case cantilever_beam_corr --target shapley --N 1000000
```

They are drawn on the figures through `reference_file` in
`conf/experiment/shapley/cantilever_beam_corr.yaml` (to redraw an existing run,
see [Figures](#figures)).

### Standardised MC kNN (Shapley)

`mc_knn_std` (Pick-Freeze kNN in the figures) is the MC kNN baseline run on inputs standardised with the
theoretical marginal means and standard deviations, i.e. the same
pre-processing as IS-CV:

```bash
uv run -m gsa_iscv.main experiment=shapley/cantilever_beam_knn_std
```

### One Optimal Density per Index (Sobol)

`optis_ranks` estimates the first-order indices with one importance sampling
density per index, learned on half of the `2N` evaluations; the other half is
split between these densities:

```bash
uv run -m gsa_iscv.main experiment=sobol/cantilever_beam 'setup.estimators=[optis_ranks]'
```

### IS-CV Component Ablation

At equal budget (`2N` evaluations), two ablations of IS-CV are available:

| Sobol estimator | Shapley estimator | Sampling density | Control variates |
|---|---|---|---|
| `iscv_ranks` | `iscv_knn` | `setup.alphas` strategy | yes |
| `cv_ranks` | `cv_knn` | `f_X` (`alphas=f_X`) | yes |
| `is_ranks` | `is_knn` | Gaussian approx. of `g_opt` (`alphas=g_opt`) | no |

The ablation configs reuse the parameters of the existing Sobol runs of the
article (`N=10000`, `n_rep=100`, `seed=42`, `alphas: null`; Sobol-G with
`a=[3, 2, 1, 1, 0.5, 0.1]`, exp_function in dimension 10) and run **only**
`cv_ranks` and `is_ranks`. The ranks, pick-freeze and IS-CV results are not
recomputed: they are merged from the saved runs when drawing the figure.

```bash
uv run -m gsa_iscv.main experiment=ablation/cantilever_beam
uv run -m gsa_iscv.main experiment=ablation/exp_function
uv run -m gsa_iscv.main experiment=ablation/sobol_g
```

Each run draws a figure with its two estimators and the reference. The
comparison figure with all five estimators is then:

```bash
uv run python scripts/figures/generate_run_figures.py logs/<ablation run> --merge logs/<existing run>
```

| Case | Existing run to merge |
|---|---|
| cantilever_beam | `cantilever_beam_sobol_2026-10-08_07-34-48` |
| exp_function | `exp_function_sobol_2026-10-08_07-37-36` |
| sobol_g | `sobol_g_sobol_2026-10-08_12-24-37` |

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
- `cantilever_beam_corr`
- `sobol_g`
- `exp_function`
- `fire_spread`
- `fire_spread_latent`

`fire_spread_latent` is the fire spread model written in Gaussian latent
coordinates, `X_i = F_i^{-1}(Phi(Z_i))`, so that importance sampling draws never
leave the input domain (the dead fuel moisture is truncated at 0). The
sensitivity indices are unchanged. `test_case.rho` correlates the latent
coordinates of the dead fuel moisture and the wind speed (0 by default; the
reference values are for `rho=0`):

```bash
uv run -m gsa_iscv.main experiment=sobol/fire_spread_latent
uv run -m gsa_iscv.main experiment=shapley/fire_spread_latent
```

Their Pick-Freeze reference values, with standard errors, are computed by
`scripts/compute_fire_spread_references.py --target sobol_first` (or `shapley`).
Both files are committed; they were computed before `sigma` was also truncated
from above, at 100 cm^-1, so that the output has finite moments. The Shapley one, with 10^6 points, still has standard
errors up to 0.009: use `--batch-size 1000000` for a more precise one.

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
- `f_X`: sample from the input distribution itself (no importance sampling; CV-only ablation).
- `random_submix`: experimental random subset of control densities plus `E[Y]` and `E[Y^2]`.

Current defaults:

- Sobol: `alphas: g_esp_var`
- Shapley: `alphas: g_opt`

Example:

```bash
uv run -m gsa_iscv.main experiment=sobol/cantilever_beam setup.alphas=g_opt
```

## Control Variate Coefficients

`setup.cv_solver` selects how IS-CV computes the control variate coefficients:

- `exact` (default): closed-form least-squares solution.
- `optimisation`: numerical minimisation with `scipy.optimize.minimize`, much
  slower when there are many expectations (Shapley effects in dimension 10).

Both solve the same problem and agree up to the optimiser precision.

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
- `figures/*.pdf`: figures in the article style (see below)

### Figures

Experiments end by drawing their figures in the article style: boxplots with the
jittered estimations, the reference value as a dashed line, a one-row legend
next to the horizontal y label, and the bundled Fontin Sans fonts. Labels and
colours of every estimator are in `METHODS` (`gsa_iscv/utils/plot_figures.py`);
the colours of neighbouring boxes are checked for colour-vision-deficiency
separation.

| Experiment | Figure |
|---|---|
| first-order Sobol | `<case>_first_order.pdf` |
| first- and total-order Sobol | `<case>_sobol_combined.pdf` (both orders on one axis) |
| Shapley with `mc` | `<case>_shapley_combined.pdf` (all methods, then without Pick-Freeze) |
| Shapley without `mc` | `<case>_shapley.pdf` |

The reference line comes from `setup.reference_file`, an .npz written by
`scripts/compute_reference_indices.py` (a file name in
`gsa_iscv/numerical_examples/ref_values/` or a path); it is copied to
`predictions/ref_values.npy`. The ablation and `cantilever_beam_knn_std`
configs set it already.

To redraw the figures of saved runs from their predictions (without rerunning
the estimators), optionally adding a reference:

```bash
uv run python scripts/figures/generate_run_figures.py logs/<run> [--reference <file>.npz]
uv run python scripts/figures/generate_run_figures.py --all
```

The article's global Sobol comparison figures (first-order-only run versus
joint first/total run, one PDF per model in `logs/global_figures/`) are
regenerated with:

```bash
uv run python scripts/figures/generate_global_sobol_comparisons.py [--model sobol_g]
```

The run pairs are listed in `RUN_PAIRS` inside the script. The other article
figures (fire spread Sobol comparison, Shapley effects of the fire spread
model, of the additive quadratic function in dimension 10 and of the
g-function) are regenerated, from the runs listed at the top of the script,
with:

```bash
uv run python scripts/figures/generate_article_figures.py
```

Ghostscript
(`rungs`, `gswin64c` or `gs`, used for tight cropping) and `pdffonts` (poppler,
used for the embedded-font checks) must be on the `PATH`. Without Ghostscript,
experiment figures fall back to Matplotlib's tight bounding box.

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
gsa_iscv/utils/                          article-style figures and fonts
scripts/compute_reference_indices.py     reference Sobol/Shapley indices
scripts/figures/                         article figure generation
tests/                                   public API and regression tests
```

## Notes

- `setup.method.kind=sobol_total` computes both first-order and total-order indices for estimators that support total-order output.
- The OpenTURNS rank-based Sobol estimator supports first-order indices only.
- Total-order IS-CV experiments can be slow because they involve nearest-neighbour searches, OpenTURNS PDF evaluations, and optimization steps.
- Results in `logs/` are ignored by Git.

## Citation

If you use this code, please cite the article:

```bibtex
@article{demange2026variance,
  title={Variance-reduced estimation of global sensitivity indices from a common input-output sample using importance sampling and control variates},
  author={Julien Demange-Chryst and Haythem Boucharif},
  journal={arXiv preprint arXiv:2612.24598},
  year={2026}
}
```

## License

No license file is currently provided.
