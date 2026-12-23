r"""Train the paper's transformer on Mess3 and write the run to runs/mess3/.

The paper's transformer runs use Mess3 at $x = 0.05$, $\alpha = 0.85$ (not Fig 1's
$x = 0.15$, $\alpha = 0.6$): their optimal loss of 0.802512 nats only matches these.
"""

import argparse
from pathlib import Path

from belief_state_geometry.model import TransformerConfig
from belief_state_geometry.processes import mess3
from belief_state_geometry.train import TrainConfig, train

X, ALPHA = 0.05, 0.85
RUNS = Path(__file__).resolve().parent.parent / "runs"


def main() -> None:
    """Train with the paper's settings unless overridden on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="mess3", help="run directory under runs/")
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--time-limit", type=float, default=TrainConfig.time_limit)
    parser.add_argument("--optimizer", default=TrainConfig.optimizer)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    args = parser.parse_args()

    train_config = TrainConfig(
        max_steps=args.max_steps,
        time_limit=args.time_limit,
        optimizer=args.optimizer,
        lr=args.lr,
    )
    metrics = train(
        mess3(X, ALPHA),
        TransformerConfig(d_vocab=3),
        train_config,
        RUNS / args.name,
        process={"name": "mess3", "x": X, "alpha": ALPHA},
    )
    last = metrics[-1]
    print(
        f"step {last['step']}: val loss {last['val_loss']:.6f}, "
        f"excess {last['excess_loss']:.2e} ({last['relative_excess']:.3%})"
    )


if __name__ == "__main__":
    main()
