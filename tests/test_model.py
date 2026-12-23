import torch

from belief_state_geometry.model import Transformer, TransformerConfig


def test_forward_returns_logits_and_every_residual_stream():
    config = TransformerConfig(d_vocab=3)
    model = Transformer(config)
    tokens = torch.randint(0, 3, (5, config.n_ctx))

    logits, resid = model(tokens)

    assert logits.shape == (5, config.n_ctx, 3)
    # The embedding, then one stream after each block.
    assert resid.shape == (config.n_layers + 1, 5, config.n_ctx, config.d_model)


def test_attention_is_causal():
    torch.manual_seed(0)
    model = Transformer(TransformerConfig(d_vocab=3))
    tokens = torch.randint(0, 3, (1, 10))
    changed = tokens.clone()
    changed[0, 6] = (changed[0, 6] + 1) % 3

    logits, resid = model(tokens)
    logits_changed, resid_changed = model(changed)

    torch.testing.assert_close(logits[:, :6], logits_changed[:, :6])
    torch.testing.assert_close(resid[:, :, :6], resid_changed[:, :, :6])
    assert not torch.allclose(logits[:, 6], logits_changed[:, 6])
