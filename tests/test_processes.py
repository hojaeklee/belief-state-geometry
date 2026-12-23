import numpy as np
import pytest

from belief_state_geometry.processes import mess3, sample, stationary, z1r

PROCESSES = {"z1r": z1r(), "mess3": mess3(0.15, 0.6)}


@pytest.mark.parametrize("T", PROCESSES.values(), ids=PROCESSES.keys())
def test_generator_is_nonnegative_and_row_stochastic(T):
    assert (T >= 0).all()
    np.testing.assert_allclose(T.sum(axis=(0, 2)), 1.0)


def test_z1r_transitions():
    T = z1r()
    assert T[0, 0, 1] == 1.0
    assert T[1, 1, 2] == 1.0
    assert T[0, 2, 0] == T[1, 2, 0] == 0.5


def test_mess3_entries_match_figure_1():
    T = mess3(0.15, 0.6)
    # Figure 1 labels the edges with 42%, 14%, 9% and 3%.
    np.testing.assert_allclose(
        T[0],
        [[0.42, 0.03, 0.03], [0.09, 0.14, 0.03], [0.09, 0.03, 0.14]],
    )
    # Mess3 is symmetric under relabelling states and tokens together.
    perm = [1, 2, 0]
    np.testing.assert_allclose(T[1][np.ix_(perm, perm)], T[0])


@pytest.mark.parametrize("T", PROCESSES.values(), ids=PROCESSES.keys())
def test_stationary_is_uniform(T):
    pi = stationary(T)
    np.testing.assert_allclose(pi, np.full(3, 1 / 3))
    np.testing.assert_allclose(pi @ T.sum(axis=0), pi)


@pytest.mark.parametrize("T", PROCESSES.values(), ids=PROCESSES.keys())
def test_sample_token_frequencies(T):
    tokens = sample(T, 60_000, np.random.default_rng(0))
    expected = stationary(T) @ T.sum(axis=2).T
    observed = np.bincount(tokens, minlength=T.shape[0]) / len(tokens)
    np.testing.assert_allclose(observed, expected, atol=0.01)


def test_z1r_sample_follows_the_cycle():
    tokens = sample(z1r(), 3_000, np.random.default_rng(1))
    # Find the phase where every third token is 0 and the next one is 1.
    phase = next(p for p in range(3) if (tokens[p::3] == 0).all())
    assert (tokens[phase + 1 :: 3] == 1).all()
