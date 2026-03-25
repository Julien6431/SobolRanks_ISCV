# Variance-based GSA with IS-CV
Software and data related to the paper ....

The proposed algorithms aim to estimate variance-based global sensitivity indices using both importance sampling and control variates.

## Getting started

In order to be able to run the algorithms locally, please execute the following command lines:
```
git clone https://github.com/Julien6431/SobolRanks_ISCV.git
cd SobolRanks_ISCV
pip install -e .
```

## Estimators

We present below some examples to show how to use the estimators in practice.

```
from gsa_iscv.methods import SobolISCVRanks, ShapleyISCVkNN

N = 10**4
test_case = TestCase(name="cantilever_beam") #load cantilever_beam test case
phi = test_case.get_phi() #get the function
input_distr = test_case.get_input_distr() #get the input distribution

shapley_estimators = ShapleyISCVkNN(phi, input_distr, N, alphas="g_var_esp")
shap_indices = shapley_estimators.get_indices() #get Shapley indices

sobol_estimators = SobolISCVRanks(phi, input_distr, N, subsets="total_order")
sobol_indices = sobol_estimators.get_indices() #get first-order and total-order Sobol indices
```

## Run experiments

To run the default experiment, please run the following command line in a terminal: 

```
uv run -m gsa_iscv.main 
```

Is it possible to change the configuration by adding extra arguments in the command line.