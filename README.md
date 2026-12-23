# Belief State Geometry

Reproducing Shai et al., *Transformers Represent Belief State Geometry in their
Residual Stream* (NeurIPS 2024): the geometry an optimal predictor must hold about a
hidden process, and whether a trained transformer holds it.

| Theory (Figure 1) | Transformer (Figure 5C) |
| :---: | :---: |
| ![Belief state geometry of Mess3](figures/mess3_msp.png) | ![Probed geometry of the Mess3 transformer](figures/mess3_probe.png) |

Left: the belief state geometry of Mess3 at $x = 0.15$, $\alpha = 0.6$, computed from
theory alone: every belief reachable in at most 10 tokens, drawn in the probability
simplex.

Right: the residual stream of the paper's transformer, trained on Mess3 at
$x = 0.05$, $\alpha = 0.85$ (the parameters its transformer runs actually used) and
mapped into the simplex by an affine probe. After about 500k steps the validation loss
is 0.802789 nats, 0.035% above the optimal 0.802512, and the probe's MSE is 0.000546
(paper: 0.000386).

## Status

- [x] Milestone 1: Mess3 belief state geometry from theory
  ([`tasks/mess3-belief-geometry.md`](tasks/mess3-belief-geometry.md)).
- [x] Milestone 2: train a transformer on Mess3 and probe its residual stream for the
  same geometry (Figure 5C).

## Layout

```
src/belief_state_geometry/processes.py  generators (z1r, mess3), stationary distribution, sampling
src/belief_state_geometry/msp.py        Bayesian belief update, reachable beliefs, optimal loss
src/belief_state_geometry/model.py      the paper's transformer, in plain PyTorch
src/belief_state_geometry/train.py      training with exact validation and checkpoints
src/belief_state_geometry/probe.py      affine probe from activations to beliefs
src/belief_state_geometry/plot.py       plot beliefs in the 2-simplex
scripts/plot_mess3_msp.py               writes figures/mess3_msp.png
scripts/train_mess3.py                  trains on Mess3, writes runs/mess3/
scripts/plot_mess3_probe.py             probes runs/mess3/, writes figures/mess3_probe.png
tests/                                  pytest suite
tasks/                                  one plan per milestone
GLOSSARY.md                             terms used across code and docs
```

## Usage

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```sh
uv sync                                    # install dependencies
uv run pytest                              # run the tests
uv run python scripts/plot_mess3_msp.py    # regenerate the theory figure
uv run python scripts/train_mess3.py       # train the transformer (about an hour)
uv run python scripts/plot_mess3_probe.py  # probe it and regenerate the probe figure
uv run ruff check && uv run ty check       # lint and type-check
```
