"""Training a transformer on a process, with exact validation and checkpoints.

A run directory holds `config.json`, `metrics.csv` (one row per checkpoint) and
`checkpoints/step_<n>.pt`.
"""

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from belief_state_geometry.model import Transformer, TransformerConfig
from belief_state_geometry.msp import optimal_loss, sequences

# Training stages shown in Fig 6A of the paper, always checkpointed when reached.
FIG6_STEPS = (10, 1_430, 4_980)


@dataclass(frozen=True)
class TrainConfig:
    """How to train; the defaults are the paper's.

    Attributes:
        max_steps: Optimizer steps to run at most.
        time_limit: Seconds to run at most, or `None` for no limit.
        batch_size: Sequences per step.
        lr: Learning rate.
        optimizer: `"sgd"` (plain, no momentum) or `"adam"`.
        seed: Seed for initialization and batch sampling.
        n_checkpoints: Number of log-spaced checkpoints, before adding the Fig 6A
            steps and the last step.
    """

    max_steps: int = 1_000_000
    time_limit: float | None = 3600.0
    batch_size: int = 64
    lr: float = 0.01
    optimizer: str = "sgd"
    seed: int = 42
    n_checkpoints: int = 30


def checkpoint_steps(max_steps: int, n: int) -> set[int]:
    """Return `n` log-spaced steps in `[1, max_steps]`, the Fig 6A steps and the end."""
    spaced = np.unique(np.geomspace(1, max_steps, n).round().astype(int))
    return {int(s) for s in spaced} | {s for s in FIG6_STEPS if s <= max_steps} | {
        max_steps
    }


def train(
    T: np.ndarray,
    model_config: TransformerConfig,
    train_config: TrainConfig,
    run_dir: str | Path,
    *,
    device: str | None = None,
    process: dict | None = None,
) -> list[dict]:
    """Train a transformer on the process with generator `T` and save the run.

    Each batch is drawn from every sequence of `n_ctx + 1` tokens the process can
    emit, by its probability; the loss covers all `n_ctx` next-token positions.
    Validation loss is exact: the probability-weighted loss over all of them.

    Args:
        T: Generator of the process.
        model_config: Shape of the transformer.
        train_config: Optimizer, budget and checkpoint settings.
        run_dir: Directory to write the run to.
        device: Torch device; CUDA when available if `None`.
        process: Description of the process, saved in `config.json`.

    Returns:
        One dict per checkpoint, with `step`, `train_loss`, `val_loss`,
        `excess_loss` and `relative_excess`.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(train_config.seed)
    generator = torch.Generator(device=device).manual_seed(train_config.seed)

    seqs, probs = sequences(T, model_config.n_ctx + 1)
    seqs_t = torch.as_tensor(seqs, device=device)
    probs_t = torch.as_tensor(probs, device=device, dtype=torch.float32)
    optimum = optimal_loss(T, model_config.n_ctx)

    model = Transformer(model_config).to(device)
    if train_config.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=train_config.lr)
    elif train_config.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=train_config.lr)
    else:
        raise ValueError(f"unknown optimizer {train_config.optimizer!r}")

    config = {
        "process": process,
        "model": asdict(model_config),
        "train": asdict(train_config),
        "optimal_loss": optimum,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    scheduled = checkpoint_steps(train_config.max_steps, train_config.n_checkpoints)
    metrics: list[dict] = []
    losses: list[torch.Tensor] = []
    start = time.monotonic()
    for step in range(1, train_config.max_steps + 1):
        idx = torch.multinomial(
            probs_t, train_config.batch_size, replacement=True, generator=generator
        )
        batch = seqs_t[idx]
        logits, _ = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.detach())

        out_of_time = (
            train_config.time_limit is not None
            and time.monotonic() - start > train_config.time_limit
        )
        if step in scheduled or out_of_time:
            val_loss = validation_loss(model, seqs_t, probs_t)
            row = {
                "step": step,
                "train_loss": torch.stack(losses).mean().item(),
                "val_loss": val_loss,
                "excess_loss": val_loss - optimum,
                "relative_excess": (val_loss - optimum) / optimum,
            }
            losses.clear()
            metrics.append(row)
            torch.save(
                {
                    "model_config": asdict(model_config),
                    "state_dict": model.state_dict(),
                    "step": step,
                    "val_loss": val_loss,
                },
                run_dir / "checkpoints" / f"step_{step}.pt",
            )
            _write_metrics(run_dir / "metrics.csv", metrics)
        if out_of_time:
            break
    return metrics


@torch.no_grad()
def validation_loss(
    model: Transformer, seqs: torch.Tensor, probs: torch.Tensor, chunk: int = 65_536
) -> float:
    """Return the probability-weighted next-token loss over every sequence.

    Args:
        model: The transformer.
        seqs: Every sequence of `n_ctx + 1` tokens, shape `(N, n_ctx + 1)`.
        probs: Their probabilities, shape `(N,)`.
        chunk: Sequences per forward pass.
    """
    model.eval()
    total = 0.0
    for i in range(0, len(seqs), chunk):
        batch = seqs[i : i + chunk]
        logits, _ = model(batch[:, :-1])
        nll = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
        total += (probs[i : i + chunk] @ nll.mean(dim=1)).item()
    model.train()
    return total


def latest_checkpoint(run_dir: str | Path) -> Path:
    """Return the path of the run's checkpoint with the highest step."""
    return max(
        (Path(run_dir) / "checkpoints").glob("step_*.pt"),
        key=lambda p: int(p.stem.removeprefix("step_")),
    )


def load_checkpoint(path: str | Path) -> tuple[Transformer, int, float]:
    """Load a checkpoint onto the CPU.

    Returns:
        The model in eval mode, its step and its validation loss.
    """
    checkpoint = torch.load(path, map_location="cpu")
    model = Transformer(TransformerConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["step"], checkpoint["val_loss"]


def _write_metrics(path: Path, metrics: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
