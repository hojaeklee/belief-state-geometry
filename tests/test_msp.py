import numpy as np

from simplex.msp import reachable_beliefs, update
from simplex.processes import mess3, z1r


def distinct(beliefs):
    return len(np.unique(beliefs.round(10), axis=0))


def test_update_z1r_from_uniform():
    eta = update(np.full(3, 1 / 3), z1r()[0])
    np.testing.assert_allclose(eta, [1 / 3, 2 / 3, 0])


def test_reachable_beliefs_counts_every_sequence():
    beliefs = reachable_beliefs(mess3(0.15, 0.6), L=4)
    assert beliefs.shape == (1 + 3 + 9 + 27 + 81, 3)
    np.testing.assert_allclose(beliefs.sum(axis=1), 1.0)
    assert (beliefs >= 0).all()


def test_z1r_msp_is_finite():
    counts = [distinct(reachable_beliefs(z1r(), L)) for L in range(4, 11)]
    assert counts[-1] == counts[0]
    # The three recurrent beliefs are the hidden states themselves.
    beliefs = {tuple(b) for b in reachable_beliefs(z1r(), 10).round(10)}
    assert {(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)} <= beliefs


def test_mess3_msp_keeps_growing():
    T = mess3(0.15, 0.6)
    counts = [distinct(reachable_beliefs(T, L)) for L in range(1, 8)]
    assert all(a < b for a, b in zip(counts, counts[1:], strict=False))
