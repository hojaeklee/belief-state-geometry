r"""The probe: an affine map $b \approx Wa + c$ from activations to belief states."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Probe:
    """An affine map from activations of width `d` to beliefs over `S` states.

    Attributes:
        W: Weights of shape `(S, d)`.
        c: Bias of shape `(S,)`.
    """

    W: np.ndarray
    c: np.ndarray

    def __call__(self, activations: np.ndarray) -> np.ndarray:
        """Map activations of shape `(N, d)` to beliefs of shape `(N, S)`."""
        return activations @ self.W.T + self.c

    def mse(self, activations: np.ndarray, beliefs: np.ndarray) -> float:
        """Return the squared error averaged over rows and belief components."""
        return float(((self(activations) - beliefs) ** 2).mean())


def fit_probe(activations: np.ndarray, beliefs: np.ndarray) -> Probe:
    """Fit the probe by least squares.

    Args:
        activations: Array of shape `(N, d)`.
        beliefs: Array of shape `(N, S)`, one ground-truth belief per row.
    """
    X = np.concatenate([activations, np.ones((len(activations), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(X, beliefs, rcond=None)
    return Probe(W=coef[:-1].T, c=coef[-1])
