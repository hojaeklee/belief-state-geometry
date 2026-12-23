"""Belief states of a generator and the Bayesian update between them."""

import numpy as np

from belief_state_geometry.processes import stationary


def update(eta: np.ndarray, T_x: np.ndarray) -> np.ndarray:
    r"""Return the belief after seeing one token: $\eta T^{(x)} / \eta T^{(x)} 1$."""
    unnormalized = eta @ T_x
    return unnormalized / unnormalized.sum()


def sequences(T: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Return every length-`L` sequence the process can emit, with its probability.

    Observation starts from `stationary(T)`. Sequences come in lexicographic order.

    Returns:
        Integer array of shape `(N, L)` and probabilities of shape `(N,)`.
    """
    V = T.shape[0]
    seqs = np.zeros((1, 0), dtype=np.int64)
    # Row m is the unnormalized belief after seqs[m]: its sum is the probability.
    vectors = stationary(T)[None, :]
    for _ in range(L):
        # unnormalized[m, x] = vectors[m] @ T[x]
        unnormalized = np.einsum("ms,xst->mxt", vectors, T).reshape(-1, T.shape[1])
        seqs = np.concatenate(
            [np.repeat(seqs, V, axis=0), np.tile(np.arange(V), len(seqs))[:, None]],
            axis=1,
        )
        keep = unnormalized.sum(axis=1) > 1e-12
        seqs, vectors = seqs[keep], unnormalized[keep]
    return seqs, vectors.sum(axis=1)


def prefix_beliefs(T: np.ndarray, seqs: np.ndarray) -> np.ndarray:
    """Return the belief after each prefix of each sequence, from `stationary(T)`.

    Args:
        T: Generator of shape `(V, S, S)`.
        seqs: Integer array of shape `(N, L)` of sequences the process can emit.

    Returns:
        Array of shape `(N, L, S)`: entry `[n, j]` is the belief after `seqs[n, :j+1]`.
    """
    N, L = seqs.shape
    eta = np.broadcast_to(stationary(T), (N, T.shape[1]))
    beliefs = np.empty((N, L, T.shape[1]))
    for j in range(L):
        unnormalized = np.einsum("ns,nst->nt", eta, T[seqs[:, j]])
        eta = unnormalized / unnormalized.sum(axis=1, keepdims=True)
        beliefs[:, j] = eta
    return beliefs


def optimal_loss(T: np.ndarray, L: int) -> float:
    """Return the optimal loss in nats for a context of `L` tokens.

    This is the cross-entropy of the optimal predictor of the token after each
    prefix of length 1 to `L`, averaged over those positions and weighted by
    sequence probability: the floor for next-token training on `L` positions.
    """
    seqs, probs = sequences(T, L)
    beliefs = prefix_beliefs(T, seqs)
    # predictions[n, j, x] = Pr(next token x | seqs[n, :j+1])
    predictions = np.einsum("njs,xst->njx", beliefs, T)
    logs = np.log(np.where(predictions > 0, predictions, 1.0))
    entropy = -(predictions * logs).sum(axis=-1)
    return float(probs @ entropy.mean(axis=1))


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
