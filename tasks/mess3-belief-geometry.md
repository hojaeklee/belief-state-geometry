# Milestone 1: Mess3 belief state geometry

Mode: easy

Goal: reproduce the right panel of Figure 1 in Shai et al. (2024), the belief state
geometry of Mess3 at $x = 0.15$, $\alpha = 0.6$, from theory alone. No transformer
yet; the probed geometry (Fig. 5C) is milestone 2. Terms follow `GLOSSARY.md`.

## Decisions

- Theory only: generator, sampler, belief update, reachable beliefs, simplex plot.
- A generator is a plain `np.ndarray` `T` of shape `(V, S, S)` with `T[x]` $= T^{(x)}$.
- Belief states: every token sequence of length $\le L = 10$ (about 88k for Mess3),
  starting from the stationary distribution.
- Z1R is the warm-up fixture: hand-checkable values and a finite MSP.
- Stack: `numpy`, `matplotlib`, `pytest`. `torch` and TransformerLens wait for
  milestone 2.
- `wz-ml/Fractal-MSPs` is only for checking numbers, not a template.
- Done when the tests pass and `figures/mess3_msp.png` matches Figure 1 by eye:
  $H_0$ top, $H_1$ bottom-right, $H_2$ bottom-left, RGB $= (\eta_2, \eta_1, \eta_0)$.

## Layout

```
src/belief_state_geometry/processes.py  z1r(), mess3(x, alpha), stationary(T), sample(T, n, rng)
src/belief_state_geometry/msp.py        update(eta, T_x), reachable_beliefs(T, L)
src/belief_state_geometry/plot.py       plot_simplex(beliefs, path)
scripts/plot_mess3_msp.py               writes figures/mess3_msp.png
tests/test_processes.py, tests/test_msp.py
```

## Steps

- [x] 1. Dependencies (`numpy`, `matplotlib`; dev `pytest`) and test layout.
- [x] 2. Z1R as `T`; tests: non-negative, $\sum_x T^{(x)}$ row-stochastic.
- [x] 3. `mess3(x, alpha)`; test: entries at $(0.15, 0.6)$ are the figure's 42/14/9/3%.
- [x] 4. `stationary(T)`: left eigenvector of $\sum_x T^{(x)}$ for eigenvalue 1;
      tests: uniform for both processes.
- [x] 5. `sample(T, n, rng)`; test: empirical token frequencies match
      $\pi T^{(x)} \mathbf{1}$.
- [x] 6. `update(eta, T_x)`; test: Z1R, uniform belief, token `0` gives
      $(\tfrac13, \tfrac23, 0)$.
- [x] 7. `reachable_beliefs(T, L)`; tests: Z1R's distinct-belief count stops growing in
      $L$, Mess3's keeps growing.
- [x] 8. `plot_simplex` and `scripts/plot_mess3_msp.py`; compare with Figure 1.

## Step changes

- 2026-12-20: Initial plan (easy mode).
- 2026-12-20: Steps 1–8 done. `tests/*` skip pydocstyle; `figures/mess3_msp.png`
  (88,573 beliefs) is committed and matches Figure 1 by eye.
