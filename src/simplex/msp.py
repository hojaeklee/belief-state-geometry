"""Belief states of a generator and the Bayesian update between them."""

import numpy as np

from simplex.processes import stationary


def update(eta: np.ndarray, T_x: np.ndarray) -> np.ndarray:
    r"""Return the belief after seeing one token: $\eta T^{(x)} / \eta T^{(x)} 1$."""
    unnormalized = eta @ T_x
    return unnormalized / unnormalized.sum()


def reachable_beliefs(T: np.ndarray, L: int) -> np.ndarray:
    """Return the belief after every possible token sequence of length at most `L`.

    Observation starts from `stationary(T)`, the belief after the empty sequence.
    Sequences the process cannot emit are skipped. Beliefs are not deduplicated.

    Returns:
        Array of shape `(N, S)`, one row per sequence, shortest sequences first.
    """
    level = stationary(T)[None, :]
    levels = [level]
    for _ in range(L):
        # unnormalized[x, m] = level[m] @ T[x]
        unnormalized = np.einsum("ms,xst->xmt", level, T).reshape(-1, T.shape[1])
        norms = unnormalized.sum(axis=1)
        keep = norms > 1e-12
        level = unnormalized[keep] / norms[keep, None]
        levels.append(level)
    return np.concatenate(levels)
