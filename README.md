# Sobol Ranks ISCV
Software and data related to the paper ....

The proposed algorithms aim to estimate Sobol indices for variance-based global sensitivity analysis by combining the rank method with both importance sampling and control variates.

## Getting started

In order to be able to run the algorithms locally, please run the following command lines in a terminal:
```
git clone https://github.com/Julien6431/SobolRanks_ISCV.git
cd SobolRanks_ISCV
pip install -e .
```

## Run experiments

To run the default experiment, please run the following command line in a terminal: 

```
python -m gsa_iscv.run 
```

Is it possible to change the configuration by adding extra arguments in the command line.