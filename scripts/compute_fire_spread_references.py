"""Pick-Freeze reference indices of the fire spread model, independent inputs.

The vectorised latent model (``fire_spread_latent``, rho=0) is evaluated in
batches, which also gives the standard error of each reference value:

    uv run python scripts/compute_fire_spread_references.py --target sobol_first
    uv run python scripts/compute_fire_spread_references.py --target shapley \
        --batch-size 1000000

The defaults of ``--batch-size`` (10^6 for first-order Sobol' indices, 10^5 for
Shapley effects, 10 batches) give files named after the total sample size. Allow
about 3 minutes for the former and 20 minutes for the latter; Shapley effects
with 10^6 points per batch take about ten times longer.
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
DEFAULT_BATCH_SIZE = {"sobol_first": 10**6, "shapley": 10**5}


def batch_indices(target, n, rng):
    """One independent Pick-Freeze estimate of the indices, from ``n`` points."""
    # Independent inputs: the physical columns of two samples can be mixed.
    XA = fire_spread_latent_to_inputs(rng.standard_normal((n, DIM)))
    XB = fire_spread_latent_to_inputs(rng.standard_normal((n, DIM)))
    yA, yB = fire_spread_rate(XA), fire_spread_rate(XB)
    mean = 0.5 * (yA.mean() + yB.mean())
    var = np.var(np.concatenate([yA, yB]))
    yA_c, yB_c = yA - mean, yB - mean

    if target == "sobol_first":
        values = np.zeros(DIM)
        for i in range(DIM):
            X = XA.copy()
            X[:, i] = XB[:, i]
            values[i] = np.mean(yB_c * (fire_spread_rate(X) - mean - yA_c)) / var
        return values

    closed = {}
    for k in range(1, DIM):
        for u in combinations(range(DIM), k):
            X = XB.copy()
            X[:, u] = XA[:, u]
            closed[u] = np.mean(yA_c * (fire_spread_rate(X) - yB))
    return _shapley_from_closed(DIM, var, lambda u: closed[tuple(int(i) for i in u)])


def compute(target, batch_size, batches=10, seed=42, verbose=False):
    """Mean of the batch estimates and its standard error."""
    rng = np.random.default_rng(seed)
    estimates = []
    start = time.time()
    for b in range(batches):
        estimates.append(batch_indices(target, batch_size, rng))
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
    args = parser.parse_args()
    if args.batches < 2:
        parser.error("--batches must be at least 2")

    batch_size = args.batch_size or DEFAULT_BATCH_SIZE[args.target]
    values, error = compute(
        args.target, batch_size, args.batches, args.seed, verbose=True
    )
    total = batch_size * args.batches
    prefix = "S" if args.target == "sobol_first" else "Sh"
    columns = np.array([f"{prefix}{i}" for i in range(1, DIM + 1)])
    key = "sobol_first" if args.target == "sobol_first" else "shapley"
    path = REF_VALUES_DIR / (
        f"fire_spread_latent_{args.target}_N{total}_seed{args.seed}_batches.npz"
    )
    np.savez_compressed(
        path,
        test_case="fire_spread_latent",
        target=args.target,
        N=total,
        seed=args.seed,
        dim=DIM,
        rho=0.0,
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
