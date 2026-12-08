r"""Pick-Freeze reference indices of the fire spread model.

The vectorised latent model (``fire_spread_latent``) is evaluated in batches,
which also gives the standard error of each reference value. ``--rho``
correlates the latent coordinates of the dead fuel moisture and the wind speed
(0 by default):

    uv run python scripts/compute_fire_spread_references.py --target sobol_first
    uv run python scripts/compute_fire_spread_references.py --target sobol_total
    uv run python scripts/compute_fire_spread_references.py --target shapley \
        --batch-size 1000000
    uv run python scripts/compute_fire_spread_references.py --target shapley \
        --rho -0.8

``sobol_total`` gives the first-order then the total-order indices (Jansen
estimator), from the same model evaluations, for independent inputs only.

The defaults of ``--batch-size`` (10^6 for Sobol' indices, 10^5 for Shapley
effects, 10 batches) give files named after the total sample size. Allow about
3 minutes for the former and 20 minutes for the latter; Shapley effects with
10^6 points per batch take about ten times longer.
"""

import argparse
import time
from itertools import combinations

import numpy as np

from gsa_iscv.methods.shapley_estimators import _shapley_from_closed
from gsa_iscv.numerical_examples.reference_indices import REF_VALUES_DIR
from gsa_iscv.numerical_examples.test_cases_examples import (
    fire_spread_latent_to_inputs,
    fire_spread_rate,
)

DIM = 10
M_D, U = 5, 7  # dead fuel moisture and wind speed, correlated by rho
DEFAULT_BATCH_SIZE = {"sobol_first": 10**6, "sobol_total": 10**6, "shapley": 10**5}


def correlate(E, rho):
    """Latent sample ``N(0, R)`` from independent standard normals ``E``."""
    Z = E.copy()
    Z[:, U] = rho * E[:, M_D] + np.sqrt(1 - rho**2) * E[:, U]
    return Z


class Sample:
    """One latent sample: its noise, coordinates, inputs and outputs."""

    def __init__(self, n, rho, rng):
        self.E = rng.standard_normal((n, DIM))
        self.Z = correlate(self.E, rho)
        self.X = fire_spread_latent_to_inputs(self.Z)


def mixed_inputs(u, kept, other, rho, cache):
    """Inputs with ``X_u`` of ``kept`` and the others drawn given ``X_u``.

    The other inputs come from ``other``, independent of ``kept``, except the
    partner of a correlated input in ``u``, drawn from its conditional law.
    """
    X = other.X.copy()
    X[:, u] = kept.X[:, u]
    for i, j in ((M_D, U), (U, M_D)):
        if rho and i in u and j not in u:
            if j not in cache:
                Z = other.Z.copy()
                Z[:, j] = rho * kept.Z[:, i] + np.sqrt(1 - rho**2) * other.E[:, j]
                cache[j] = fire_spread_latent_to_inputs(Z)[:, j]
            X[:, j] = cache[j]
    return X


def batch_indices(target, n, rng, rho=0.0):
    """One independent Pick-Freeze estimate of the indices, from ``n`` points."""
    A, B = Sample(n, rho, rng), Sample(n, rho, rng)
    yA, yB = fire_spread_rate(A.X), fire_spread_rate(B.X)
    mean = 0.5 * (yA.mean() + yB.mean())
    var = np.var(np.concatenate([yA, yB]))
    yA_c, yB_c = yA - mean, yB - mean
    cache = {}

    if target in ("sobol_first", "sobol_total"):
        # X_i of B, the others of A: shares X_i with B, X_{-i} with A.
        first, total = np.zeros(DIM), np.zeros(DIM)
        for i in range(DIM):
            y = fire_spread_rate(mixed_inputs((i,), B, A, rho, cache))
            first[i] = np.mean(yB_c * (y - mean - yA_c)) / var
            total[i] = 0.5 * np.mean((yA - y) ** 2) / var
        return first if target == "sobol_first" else np.concatenate([first, total])

    closed = {}
    for k in range(1, DIM):
        for u in combinations(range(DIM), k):
            X = mixed_inputs(u, A, B, rho, cache)
            closed[u] = np.mean(yA_c * (fire_spread_rate(X) - yB))
    return _shapley_from_closed(DIM, var, lambda u: closed[tuple(int(i) for i in u)])


def compute(target, batch_size, batches=10, seed=42, verbose=False, rho=0.0):
    """Mean of the batch estimates and its standard error."""
    rng = np.random.default_rng(seed)
    estimates = []
    start = time.time()
    for b in range(batches):
        estimates.append(batch_indices(target, batch_size, rng, rho))
        if verbose:
            print(
                f"batch {b + 1}/{batches} {time.time() - start:.0f}s",
                np.round(estimates[-1], 3),
                flush=True,
            )
    estimates = np.array(estimates)
    return estimates.mean(axis=0), estimates.std(axis=0, ddof=1) / np.sqrt(batches)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--target", choices=DEFAULT_BATCH_SIZE, required=True)
    parser.add_argument("--batch-size", type=int, help="Points per batch")
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rho", type=float, default=0.0, help="Latent correlation")
    args = parser.parse_args()
    if args.batches < 2:
        parser.error("--batches must be at least 2")
    if args.target == "sobol_total" and args.rho:
        # The total-order indices would need X_i drawn given X_{-i}.
        parser.error("--target sobol_total requires independent inputs (--rho 0)")

    batch_size = args.batch_size or DEFAULT_BATCH_SIZE[args.target]
    values, error = compute(
        args.target, batch_size, args.batches, args.seed, verbose=True, rho=args.rho
    )
    total = batch_size * args.batches
    indices = range(1, DIM + 1)
    if args.target == "shapley":
        columns = np.array([f"Sh{i}" for i in indices])
    else:
        columns = np.array([f"S{i}" for i in indices])
        if args.target == "sobol_total":
            columns = np.concatenate([columns, [f"ST{i}" for i in indices]])
    key = args.target
    tag = f"_rho{args.rho:g}" if args.rho else ""
    path = REF_VALUES_DIR / (
        f"fire_spread_latent{tag}_{args.target}_N{total}_seed{args.seed}_batches.npz"
    )
    np.savez_compressed(
        path,
        test_case="fire_spread_latent",
        target=args.target,
        N=total,
        seed=args.seed,
        dim=DIM,
        rho=args.rho,
        values=values,
        columns=columns,
        standard_error=error,
        **{f"{key}_values": values, f"{key}_columns": columns},
    )
    print("values        ", values.round(4))
    print("standard error", error.round(4))
    print("saved", path)


if __name__ == "__main__":
    main()
