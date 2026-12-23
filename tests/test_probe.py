import numpy as np

from belief_state_geometry.probe import fit_probe


def test_fit_probe_recovers_known_affine_map():
    rng = np.random.default_rng(0)
    activations = rng.normal(size=(2000, 8))
    W = rng.normal(size=(3, 8))
    c = np.array([0.2, -0.1, 0.5])
    noise = 1e-3 * rng.normal(size=(2000, 3))
    beliefs = activations @ W.T + c + noise

    probe = fit_probe(activations, beliefs)

    np.testing.assert_allclose(probe.W, W, atol=1e-3)
    np.testing.assert_allclose(probe.c, c, atol=1e-3)
    # The residual is the noise, whose variance is 1e-6.
    assert 0.5e-6 < probe.mse(activations, beliefs) < 2e-6


def test_probe_maps_new_activations():
    rng = np.random.default_rng(1)
    activations = rng.normal(size=(500, 4))
    W = rng.normal(size=(3, 4))
    probe = fit_probe(activations, activations @ W.T + 1.0)

    new = rng.normal(size=(10, 4))
    np.testing.assert_allclose(probe(new), new @ W.T + 1.0, atol=1e-8)
