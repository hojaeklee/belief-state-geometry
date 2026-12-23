import csv

import pytest

from belief_state_geometry.model import TransformerConfig
from belief_state_geometry.processes import z1r
from belief_state_geometry.train import (
    TrainConfig,
    latest_checkpoint,
    load_checkpoint,
    train,
)


def test_short_run_on_z1r_lowers_loss_and_saves_checkpoints(tmp_path):
    model_config = TransformerConfig(d_vocab=2, n_layers=1, d_model=16, d_mlp=32)
    train_config = TrainConfig(max_steps=300, lr=0.1, n_checkpoints=5)

    metrics = train(z1r(), model_config, train_config, tmp_path, device="cpu")

    assert metrics[-1]["val_loss"] < metrics[0]["val_loss"]
    assert metrics[-1]["step"] == 300
    with open(tmp_path / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == [m["step"] for m in metrics]
    assert len(list((tmp_path / "checkpoints").iterdir())) == len(metrics)

    model, step, val_loss = load_checkpoint(latest_checkpoint(tmp_path))
    assert step == 300
    assert val_loss == pytest.approx(metrics[-1]["val_loss"])
    assert model.config == model_config
