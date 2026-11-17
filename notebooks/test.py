# %%
"""Quick visual check of the article figure style on random data."""

import matplotlib.pyplot as plt
import numpy as np

from gsa_iscv.utils.plot_figures import TEMPLATES, draw_single

J = 5
n_rep = 100

rng = np.random.default_rng(42)

data = {
    "ref_values": rng.random(J),
    "pick_freeze": rng.random((n_rep, J)),
    "ranks": rng.random((n_rep, J)),
    "iscv_ranks": rng.random((n_rep, J)),
    "cv_ranks": rng.random((n_rep, J)),
    "is_ranks": rng.random((n_rep, J)),
}

fig, n_points = draw_single(data, TEMPLATES["first"])
plt.show()

# %%
