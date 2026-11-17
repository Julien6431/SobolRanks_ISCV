# %%
"""Quick visual check of the boxplot figure style on random data."""

import matplotlib.pyplot as plt
import numpy as np

from gsa_iscv.utils.plot_figures import plot_boxplots

J = 5
n_rep = 100

np.random.seed(42)

data = {
    "ref_values": np.random.rand(J),
    "pick_freeze": np.random.rand(n_rep, J),
    "ranks": np.random.rand(n_rep, J),
    "iscv_ranks": np.random.rand(n_rep, J),
    "meaiscv_ranks": np.random.rand(n_rep, J),
}

fig, ax = plot_boxplots(data, title="Estimator comparison")
plt.show()

# %%
