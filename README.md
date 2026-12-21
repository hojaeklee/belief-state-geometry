# Simplex

Reproducing Shai et al., *Transformers Represent Belief State Geometry in their
Residual Stream* (NeurIPS 2024): the geometry an optimal predictor must hold about a
hidden process, and whether a trained transformer holds it.

![Belief state geometry of Mess3](figures/mess3_msp.png)

The figure is the belief state geometry of Mess3 at $x = 0.15$, $\alpha = 0.6$
(Figure 1, right, of the paper), computed from theory alone: every belief reachable
in at most 10 tokens, drawn in the probability simplex.

## Status

- [x] Milestone 1: Mess3 belief state geometry from theory
  ([`tasks/mess3-belief-geometry.md`](tasks/mess3-belief-geometry.md)).
- [ ] Milestone 2: train a transformer on Mess3 and probe its residual stream for the
  same geometry (Figure 5C).

## Layout

```
src/simplex/processes.py   generators (z1r, mess3), stationary distribution, sampling
src/simplex/msp.py         Bayesian belief update and reachable belief states
src/simplex/plot.py        plot beliefs in the 2-simplex
scripts/plot_mess3_msp.py  writes figures/mess3_msp.png
tests/                     pytest suite
tasks/                     one plan per milestone
GLOSSARY.md                terms used across code and docs
```

## Usage

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```sh
uv sync                                # install dependencies
uv run pytest                          # run the tests
uv run python scripts/plot_mess3_msp.py  # regenerate the figure
uv run ruff check && uv run ty check   # lint and type-check
```
