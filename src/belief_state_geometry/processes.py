"""Generators of the processes in Shai et al. (2024), and sampling from them.

A generator is an array `T` of shape `(V, S, S)` with
`T[x, i, j] = Pr(token x, next state j | state i)`.
"""

import numpy as np


def z1r() -> np.ndarray:
    """Return the Zero-One-Random generator.

    State 0 emits `0` and moves to state 1, state 1 emits `1` and moves to state 2,
    and state 2 emits a fair coin flip and moves to state 0.
    """
    T = np.zeros((2, 3, 3))
    T[0, 0, 1] = 1.0
    T[1, 1, 2] = 1.0
    T[0, 2, 0] = 0.5
    T[1, 2, 0] = 0.5
    return T


def mess3(x: float, alpha: float) -> np.ndarray:
    r"""Return the Mess3 generator.

    The hidden state stays put with probability $1 - 2x$ and jumps to each other
    state with probability $x$; the new state $j$ then emits token $j$ with
    probability $\alpha$ and each other token with probability $(1 - \alpha)/2$.

    Args:
        x: Probability of jumping to each of the two other states.
        alpha: Probability that a state emits its own token.
    """
    y = 1.0 - 2.0 * x
    beta = (1.0 - alpha) / 2.0
    move = np.full((3, 3), x)
    np.fill_diagonal(move, y)
    emit = np.full((3, 3), beta)
    np.fill_diagonal(emit, alpha)
    # T[a, i, j] = move[i, j] * emit[j, a]
    return move[None, :, :] * emit.T[:, None, :]


def stationary(T: np.ndarray) -> np.ndarray:
    r"""Return the stationary distribution over hidden states.

    This is the left eigenvector of $\sum_x T^{(x)}$ for eigenvalue 1, normalized
    to sum to 1.
    """
    values, vectors = np.linalg.eig(T.sum(axis=0).T)
    pi = np.real(vectors[:, np.argmin(np.abs(values - 1.0))])
    return pi / pi.sum()


def sample(T: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `n` tokens, starting from a hidden state drawn from `stationary(T)`.

    Returns:
        Integer array of shape `(n,)`.
    """
    V, S, _ = T.shape
    # For each state, the cumulative distribution over (token, next state) pairs.
    cdf = np.cumsum(T.transpose(1, 0, 2).reshape(S, V * S), axis=1)
    state = rng.choice(S, p=stationary(T))
    u = rng.random(n)
    tokens = np.empty(n, dtype=np.int64)
    for t in range(n):
        k = min(int(np.searchsorted(cdf[state], u[t], side="right")), V * S - 1)
        tokens[t], state = divmod(k, S)
    return tokens
