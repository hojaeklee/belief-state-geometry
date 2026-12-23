"""Write figures/mess3_probe.png, the probed geometry of the Mess3 transformer (Fig 5C).

Fits the probe from the final residual stream (before the final LayerNorm) of the
last checkpoint in runs/<name>/ to the belief after every prefix of every length-10
sequence, and prints its MSE next to the paper's.
"""

import argparse
import json
from pathlib import Path

import torch

from belief_state_geometry.msp import prefix_beliefs, sequences
from belief_state_geometry.plot import plot_simplex
from belief_state_geometry.probe import fit_probe
from belief_state_geometry.processes import mess3
from belief_state_geometry.train import latest_checkpoint, load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "mess3_probe.png"
# In-sample MSE of the reference's final Mess3 checkpoint (paper Fig S1: 0.0004).
PAPER_MSE = 0.000386


def main() -> None:
    """Probe the last checkpoint of the run and plot the probed geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="mess3", help="run directory under runs/")
    args = parser.parse_args()
    run_dir = ROOT / "runs" / args.name

    process = json.loads((run_dir / "config.json").read_text())["process"]
    T = mess3(process["x"], process["alpha"])
    model, step, val_loss = load_checkpoint(latest_checkpoint(run_dir))

    seqs, _ = sequences(T, model.config.n_ctx)
    with torch.no_grad():
        _, resid = model(torch.as_tensor(seqs))
    activations = resid[-1].flatten(0, 1).numpy()
    beliefs = prefix_beliefs(T, seqs).reshape(-1, T.shape[1])

    probe = fit_probe(activations, beliefs)
    plot_simplex(probe(activations), OUT, colors=beliefs)
    print(f"step {step}, val loss {val_loss:.6f}: {len(beliefs)} rows -> {OUT}")
    print(f"probe MSE {probe.mse(activations, beliefs):.6f} (paper {PAPER_MSE})")


if __name__ == "__main__":
    main()
