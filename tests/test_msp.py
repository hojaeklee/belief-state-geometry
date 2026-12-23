import numpy as np
import pytest

from belief_state_geometry.msp import (
    optimal_loss,
    prefix_beliefs,
    reachable_beliefs,
    sequences,
    update,
)
from belief_state_geometry.processes import mess3, stationary, z1r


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


def test_sequences_z1r_length_3():
    seqs, probs = sequences(z1r(), 3)
    got = {"".join(map(str, s)): p for s, p in zip(seqs, probs, strict=True)}
    # Two coin-flip completions from each of the three equally likely start states.
    expected = dict.fromkeys(["010", "011", "100", "110", "001", "101"], 1 / 6)
    assert got == pytest.approx(expected)


def test_sequences_mess3_probabilities_sum_to_one():
    seqs, probs = sequences(mess3(0.15, 0.6), 5)
    assert seqs.shape == (3**5, 5)
    assert probs.sum() == pytest.approx(1.0)


def test_prefix_beliefs_z1r_by_hand():
    beliefs = prefix_beliefs(z1r(), np.array([[0, 1, 0]]))
    np.testing.assert_allclose(beliefs[0], [[1 / 3, 2 / 3, 0], [0, 0, 1], [1, 0, 0]])


def test_prefix_beliefs_agree_with_repeated_updates():
    T = mess3(0.15, 0.6)
    seq = [2, 0, 0, 1, 2]
    beliefs = prefix_beliefs(T, np.array([seq]))
    eta = stationary(T)
    for j, x in enumerate(seq):
        eta = update(eta, T[x])
        np.testing.assert_allclose(beliefs[0, j], eta)


def test_prefix_beliefs_shape_and_normalization():
    seqs, _ = sequences(mess3(0.15, 0.6), 4)
    beliefs = prefix_beliefs(mess3(0.15, 0.6), seqs)
    assert beliefs.shape == (3**4, 4, 3)
    np.testing.assert_allclose(beliefs.sum(axis=-1), 1.0)


def test_optimal_loss_z1r_one_token():
    # After either first token, the next token has probabilities (1/3, 2/3) or
    # (2/3, 1/3): the same entropy either way.
    assert optimal_loss(z1r(), 1) == pytest.approx(np.log(3) - 2 / 3 * np.log(2))


def test_optimal_loss_mess3_matches_reference():
    # The reference implementation's optimum for context 10, in nats, for the
    # Mess3 parameters its transformer was trained on.
    assert optimal_loss(mess3(0.05, 0.85), 10) == pytest.approx(0.802512, abs=1e-6)


def test_mess3_msp_keeps_growing():
    T = mess3(0.15, 0.6)
    counts = [distinct(reachable_beliefs(T, L)) for L in range(1, 8)]
    assert all(a < b for a, b in zip(counts, counts[1:], strict=False))
