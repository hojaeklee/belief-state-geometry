# RRXOR generator and its mixed-state presentation

Question: what exactly is the Random-Random-XOR (RRXOR) generator used in Shai et al.
(2024), Fig. 7A, and does its mixed-state presentation (MSP) have 36 distinct belief
states in a 4-simplex?

Short answer: yes. All three sources (the paper's appendix, the reference code, and the
cited literature) agree on one 5-state generator, written below in this repo's
convention `T[x, i, j]` $= \Pr(x, s_j \mid s_i)$. Starting from the stationary
distribution, the MSP has **36 belief states: 31 transient and 5 recurrent**. The
recurrent ones are the 5 vertices of the simplex. The 36 includes the transient states.

## The generator

The process repeats a three-step cycle: emit a fair random bit, emit another fair random
bit, then emit the XOR of the two
([Riechers & Crutchfield 2018, Part II, Sec. VII][rc2]).

Hidden states, in the order the reference code uses
([`epsilon_transformers/process/processes.py`, class `RRXOR`][et-proc]):

| index | name | meaning | emits | next state |
|---|---|---|---|---|
| 0 | `S` | start of cycle, phase $\varphi = 0$ | `0` or `1`, each w.p. $1/2$ | `0` or `1` (the bit just emitted) |
| 1 | `0` | first bit was 0 | `0` w.p. $1/2$ / `1` w.p. $1/2$ | `F` / `T` |
| 2 | `1` | first bit was 1 | `0` w.p. $1/2$ / `1` w.p. $1/2$ | `T` / `F` |
| 3 | `T` | XOR is true | `1` w.p. 1 | `S` |
| 4 | `F` | XOR is false | `0` w.p. 1 | `S` |

Riechers & Crutchfield name the last two states $X_\text{true}$ and $X_\text{false}$
([Fig. 4][rc2]).

$$
T^{(0)} = \begin{pmatrix}
0 & \tfrac12 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & \tfrac12 \\
0 & 0 & 0 & \tfrac12 & 0 \\
0 & 0 & 0 & 0 & 0 \\
1 & 0 & 0 & 0 & 0
\end{pmatrix},
\qquad
T^{(1)} = \begin{pmatrix}
0 & 0 & \tfrac12 & 0 & 0 \\
0 & 0 & 0 & \tfrac12 & 0 \\
0 & 0 & 0 & 0 & \tfrac12 \\
1 & 0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0
\end{pmatrix}
$$

These are exactly the matrices printed in the paper's Appendix A.3
([Shai et al. 2024, App. A.3][paper]). They also equal the reference code's
`RRXOR(pR1=0.5, pR2=0.5)`. The reference code takes the two random-bit probabilities
as parameters, $p_{R1}$ (from `S`) and $p_{R2}$ (from `0` and `1`); the paper only uses
$1/2$. The generator is unifilar: each state and token picks at most one next state.
That is why it can also serve as the process's $\varepsilon$-machine
([Riechers & Crutchfield 2018, Fig. 4][rc2]).

The same thing in code (matches `src/simplex/processes.py` conventions):

```python
T = np.zeros((2, 5, 5))          # states S, 0, 1, T, F
T[0, 0, 1] = T[1, 0, 2] = 0.5    # S: first random bit
T[0, 1, 4] = T[1, 1, 3] = 0.5    # 0: second bit; 0 xor 0 -> F, 0 xor 1 -> T
T[0, 2, 3] = T[1, 2, 4] = 0.5    # 1: second bit; 1 xor 0 -> T, 1 xor 1 -> F
T[1, 3, 0] = 1.0                 # T emits 1
T[0, 4, 0] = 1.0                 # F emits 0
```

## Stationary distribution

$$
\pi = \left(\tfrac13, \tfrac16, \tfrac16, \tfrac16, \tfrac16\right)
\quad\text{over } (S, 0, 1, T, F).
$$

Each of the three phases carries mass $1/3$, and within a phase the mass is split evenly.
Computed as the left eigenvector of $\sum_x T^{(x)}$ for eigenvalue 1, the same way as
`simplex.processes.stationary`. The paper's training data starts each sequence from the
stationary distribution ([App. A.6][paper]), and the reference code roots its MSP tree at
`steady_state_vector` ([`Process.derive_mixed_state_presentation`][et-process]).

## Belief-state count: verified

Script: `research/rrxor_msp_check.py` (run with
`uv run python -I research/rrxor_msp_check.py`). It starts from $\pi$ and applies
$\eta' = \eta T^{(x)} / (\eta T^{(x)} \mathbf 1)$ to every token sequence with nonzero
probability. Beliefs are deduplicated after rounding to $d$ decimals.

| sequences | beliefs (with repeats) | distinct, $d = 5$ | $d = 8$ | $d = 10$ |
|---|---|---|---|---|
| lengths $0..10$ | 1047 | **36** | 36 | 36 |
| lengths $0..11$ | 1723 | **36** | – | – |

- The count does not depend on the tolerance. All 36 beliefs have entries in
  $\{0, \tfrac16, \tfrac15, \tfrac14, \tfrac13, \tfrac25, \tfrac12, \tfrac35, \tfrac23, 1\}$,
  and the minimum max-norm distance between two distinct beliefs is $2/15 \approx 0.133$.
  Any rounding from 2 to 12 decimals gives the same set.
- Distinct beliefs seen by maximum sequence length $L = 0, 1, \dots, 6$:
  1, 3, 7, 15, 27, 34, 36. The count stays at 36 through $L = 14$. Every belief is
  reached by length 6, well inside the paper's context window of 10.
- MSP graph: **5 recurrent states**, which are the delta beliefs $e_S, e_0, e_1, e_T, e_F$
  (an observer always synchronizes eventually), and **31 transient states**, which
  includes the root $\pi$.
- The 36 belief vectors have affine rank 4, so they span the whole 4-simplex
  $\Delta^4$.
- Degeneracy: the 36 states give only 11 distinct values of $\Pr(\text{next} = 0)$.
  This is the many-to-one mapping from beliefs to next-token predictions that Fig. 7D
  depends on.

## Sources and how they agree

| claim | paper | reference code | Riechers & Crutchfield 2018 |
|---|---|---|---|
| matrices $T^{(0)}, T^{(1)}$ | App. A.3, as above | identical, state order `S,0,1,T,F` | Fig. 4 (diagram, same machine) |
| 36 distinct belief states | Sec. 3.2 and Fig. 7 caption | notebook output: "Unique beliefs with rounding to 5 decimal points: 36" out of 1723 tree nodes, tree depth 11 ([`examples/rrxor.ipynb`][et-nb], [`rrxor_simplex.ipynb`][et-nb2]) | "31 transient states of uncertainty, in addition to the five recurrent states — 36 causal states in total" (Sec. VII, Fig. 7) |
| lives in a 4-simplex | Fig. 7B | 5-dim beliefs | 5-state machine |

## Differences and caveats

1. **Which states the 36 counts.** It counts *transient plus recurrent* states: 31 + 5.
   The reference code builds a tree of every sequence up to depth `n_ctx + 1` = 11,
   rooted at $\pi$ and including the root. It then deduplicates with
   `round(b, 5)`. That is all states reachable from $\pi$, so it matches the
   literature's S-MSP count. A recurrent-only count would give 5.
2. **Citation [28].** The paper's ref [28] is *P. M. Riechers and J. P. Crutchfield,
   "Spectral simplicity of apparent complexity, Part II: Exact complexities and
   complexity spectra", Chaos 28:033116 (2018)*
   ([arXiv:1706.00883][rc2]). It is not a Crutchfield–Feldman paper, as the question
   assumed. That paper is the source of the 36 = 31 + 5 statement. RRXOR is usually traced
   back to Crutchfield & Feldman, "Regularities unseen, randomness observed" (Chaos
   2003), but I did not check that paper here, and the Shai et al. paper does not cite it
   for RRXOR.
3. **State ordering.** The paper's appendix matrices use the reference code's order
   (`S, 0, 1, T, F`). Riechers & Crutchfield draw the machine with states named phase-0,
   `0`, `1`, $X_\text{true}$, $X_\text{false}$ and print no matrices, so they impose no
   index order. Any reordering is a permutation of the simplex vertices and leaves the
   count and the geometry unchanged.
4. **Fractal-MSPs** ([wz-ml/Fractal-MSPs][fm], `msps.ipynb`, cloned at HEAD on
   2026-12-21) has no RRXOR definition. Its 4 "xor" matches are byte sequences inside
   base64-encoded plot images, not code, so it adds nothing here.
5. **Token count vs. tree nodes.** "1723" in the reference notebooks is the number of
   nodes in the depth-11 tree, with impossible branches pruned. The script reproduces
   that number exactly, which suggests the tree semantics match.

[paper]: https://arxiv.org/abs/2405.15943
[rc2]: https://arxiv.org/abs/1706.00883
[et-proc]: https://github.com/adamimos/epsilon-transformers/blob/main/epsilon_transformers/process/processes.py
[et-process]: https://github.com/adamimos/epsilon-transformers/blob/main/epsilon_transformers/process/Process.py
[et-nb]: https://github.com/adamimos/epsilon-transformers/blob/main/examples/rrxor.ipynb
[et-nb2]: https://github.com/adamimos/epsilon-transformers/blob/main/examples/rrxor_simplex.ipynb
[fm]: https://github.com/wz-ml/Fractal-MSPs
