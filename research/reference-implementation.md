# What the reference implementation actually did

Research notes on the details that Shai et al. 2024 (arXiv [2405.15943](https://arxiv.org/abs/2405.15943)) leave out, recovered from the authors' code at [adamimos/epsilon-transformers](https://github.com/adamimos/epsilon-transformers).

## Sources and how to read the citations

- **Paper**: arXiv 2405.15943 v1 full text, appendix A.1 and A.5–A.8, plus the Fig. 6 and Fig. 7 captions.
- **Snapshot repo**: branch `lucas/neurips-submission`, commit [`5c318cd`](https://github.com/adamimos/epsilon-transformers/tree/5c318cdf9f23f017879e0a94187f046686ca39f1) (2024-05-22). Only this branch has `legacy/epsilon-transformers/`, `examples/Figure6.ipynb`, `examples/Figure7.ipynb` and the saved models in `examples/models/`. `main` does not have them. Paths below without a prefix are relative to this commit. Permalink base: `https://github.com/adamimos/epsilon-transformers/blob/5c318cdf9f23f017879e0a94187f046686ca39f1/<path>#L<n>`.
- **Checkpoint upload script**: `epsilon_transformers/upload_to_s3.py` at commit [`42b2fbd`](https://github.com/adamimos/epsilon-transformers/blob/42b2fbd78cb280c98546b79be1215832a5a28969/epsilon_transformers/upload_to_s3.py) (2024-05-08). It is not on the snapshot branch, but it is the code that renamed W&B checkpoints to the numbers used in the figures.
- **Notebook citations** use the form `Figure6.ipynb` cell *c*, line *l*. Cells are numbered from 0 (markdown cells included) and lines from 1 within the cell source.
- **TransformerLens defaults** were checked against tag `v1.17.0`, the release current in May 2024. `pyproject.toml` does not pin the version, so the exact version used is unknown.

Paper models were trained with the legacy scripts. This is stated in paper A.8.3, and the keys in `examples/models/*/train_config.json` (`n_iters`, `num_epochs`, `init_weights`) are the legacy sweep keys. The newer `epsilon_transformers/training/train.py` did not train them.

---

## 1. Training budget, optimizer, init, TransformerLens config

### Data and loss: every step draws fresh, exact samples, and every position is trained

- The script enumerates **every length-11 sequence with nonzero probability** and its probability from a mixed-state tree of depth $n_{ctx}+1 = 11$ rooted at the stationary distribution (`legacy/epsilon-transformers/run_sweeps_mess3.py` L52, L82; `legacy/.../epsilon_transformers/training.py` L67–91, using `collect_path_probs_with_paths`, `comp_mech/comp_mech.py` L227–247). Then $X = $ `seqs[:, :-1]` and $Y = $ `seqs[:, 1:]` (training.py L88–89).
- **Each "epoch"** calls `build_probabilistic_dataset`, which draws `np.random.multinomial(batch_size, probs, size=n_iters)` and divides by `batch_size` (training.py L108–120, run_sweeps_mess3.py L102–117). Each of the `n_iters` SGD steps then uses weights equal to (count of each sequence in a multinomial sample of 64) / 64.
- **Per-step loss** (run_sweeps_mess3.py L132–149, `compute_val_losses` L238–244): unreduced CE of shape `(seqs, n_ctx)` → per-position loss $\ell_p = \sum_b w_b\,\mathrm{CE}_{b,p}$ → `mean_loss` $= \frac{1}{10}\sum_p \ell_p$. This equals the plain mean CE over 64 i.i.d. sequences drawn from the stationary process, with **all 10 positions trained**, including the last one, which predicts token 11. The Mess3 script drops zero-weight rows before the forward pass. The RRXOR script runs the full enumeration with zero weights. The two are mathematically identical (see the `diff` of the two scripts below).
- **Validation after every epoch** uses the exact probability-weighted loss over the full enumeration (run_sweeps_mess3.py L158–175). A checkpoint is saved to W&B **every epoch** as `model_epoch_{i}` (L177–181).
- **There is no BOS token.** Inputs are raw token ids, with $d_{vocab}=3$ for Mess3 and $2$ for RRXOR. Every training window starts in a hidden state drawn from the stationary distribution, because the tree root is the stationary distribution (`comp_mech.py` L167–169). This matches paper A.6.
- `minimum_cross_entropy = myopic_entropy(MSP_tree)[1:]`, i.e. $h_2,\dots,h_{11}$ in nats, where $h_L = H(L) - H(L-1)$ (run_sweeps_mess3.py L52–54). This is used only to log `relative_loss` $= \ell_p / h_{p+2}$.

### Optimizer and schedule

- `build_optimizer`: `optim.SGD(params, lr, weight_decay)` or `optim.Adam`, with no momentum argument (training.py L147–165). Both final configs use `"optimizer": "sgd"`, `"learning_rate": 0.01`, `"weight_decay": 0` (`examples/models/mess3/train_config.json`, `examples/models/rrxor/train_config.json`).
- **The learning rate is constant.** There is no scheduler, warmup or gradient clipping in `sweep_train` / `train_epoch_prob` (run_sweeps_mess3.py L72–181). The `scheduler.step` in training.py L193 belongs to an unused `train_model` function.
- The sweep YAMLs (`experiments/{mess3,RRXOR}_sweep/*_sweep_cfg.yaml`) list random-search grids over lr, batch size, d_model and so on, with `n_iters: 50` and `num_epochs: 150`. The final long runs used different fixed values, which are recorded in `train_config.json`.

### Budget actually used

A checkpoint's number is the count of **input tokens trained**: $\text{tokens} = n_{iters}\cdot B\cdot n_{ctx}\cdot(\text{epoch}+1)$ (`upload_to_s3.py`@42b2fbd L198, with the same formula for the val log at L139). One step therefore equals $B\cdot n_{ctx}$ = 640 tokens = 64 sequences.

| | Mess3 ($x=0.05,\ \alpha=0.85$) | RRXOR |
|---|---|---|
| W&B run → S3 collection | `gydimwxn` → `mess3-0.05-0.85-longrun` (upload_to_s3.py L155, L164) | `vfs4q106` → `rrxor` (L154, L160) |
| `batch_size`, `n_iters` (steps/epoch) | 64, **10** | 64, **25** |
| `num_epochs` configured | 1,000,000 (this is the paper's "1,000,000 epochs") | 150,000,000 |
| Checkpoint used in the paper | `629209600.pt` | `509376000.pt` (the last one on S3; `scripts/save_models_locally.py` L46–49) |
| → epochs / SGD steps | 98,314 epochs / **983,140 steps** | 31,836 epochs / **795,900 steps** |
| → sequences seen | ≈ **62.9 M** (629.2 M input tokens) | ≈ **50.9 M** (509.4 M input tokens) |
| Run length on S3 | 99,939 checkpoints, last `639622400.pt` (`examples/mess3_simplex.ipynb` cell 3 output) | 31,785 `.pt` files (`examples/load_experiment_data.ipynb` cell 16 output) |

The paper's "1,000,000 epochs" is the configured cap, not the amount of training done, and a legacy "epoch" is only 10 (Mess3) or 25 (RRXOR) SGD steps. The Mess3 run was stopped at about 99.9k epochs, and the figures use a checkpoint slightly before the end. The notebooks call it "the lowest loss network" (`Figure6.ipynb` cell 32, line 52), but I could not check that claim because the CSV lives on S3.

**Final loss compared with the optimum (Mess3).** `mess3_simplex.ipynb` cells 5–6 show the S3 `val_log.csv` for the Mess3 run. Its minimum `val_loss` is **0.802605 nats**, the last row has `val_loss` 0.802674 and `val_relative_loss` 1.000204, and the first row (6,400 tokens) has `val_loss` 0.882340. I computed the optimum with the same metric, the mean over positions of $h_2..h_{11}$ for Mess3(0.05, 0.85): **0.802512 nats** (my script, enumerating all $3^{11}$ sequences). The best checkpoint is therefore about $1.2\times10^{-4}$ above optimal, a relative excess of about 0.01%. For RRXOR, the optimum under the same metric is 0.578185 nats. The notebooks show only the first five val-log rows (val_loss 0.6928 → 0.6756), so **the final RRXOR loss is not recorded in the repo**.

### Exact TransformerLens config

`build_network` (training.py L123–144) fills `HookedTransformerConfig` from the run config. The loader used for the figures (`HackyPersister.load_model` → `RawModelConfig.to_hooked_transformer`, `epsilon_transformers/persistence.py` L34–54, `training/configs/model_configs.py` L17–32) rebuilds the same architecture from TL defaults:

| field | Mess3 | RRXOR | source |
|---|---|---|---|
| `n_layers` | 4 | 4 | train_config.json |
| `d_model` | 64 | **128** | train_config.json |
| `n_heads` × `d_head` | 1 × 8 | **4 × 16** | train_config.json |
| `d_mlp` | 256 | 512 | `4*d_model`, training.py L130 |
| `n_ctx` | 10 | 10 | train_config.json |
| `d_vocab` (no BOS) | 3 | 2 | train_config.json; `d_vocab_out` defaults to `d_vocab` |
| `act_fn` | relu | relu | |
| `normalization_type` | `"LN"`: **pre-LN with learnable `w`, `b`** (`ln1`, `ln2`, `ln_final`) | same | config; state-dict keys `blocks.*.ln{1,2}.{w,b}`, `ln_final.{w,b}` |
| positional embedding | TL default `"standard"`: **learned absolute** `pos_embed.W_pos` (10 × d_model) | same | not set → default (TL v1.17 `HookedTransformerConfig.py` L198); key present in the checkpoint |
| attention | causal, `use_attn_scale=True` ($1/\sqrt{d_{head}}$) | same | config |
| biases | all present, including unembed `b_U` | same | state-dict keys |
| `seed` | 42 (TL seeds init with it) | 42 | config |
| init | `init_weights=True`, TL default `init_mode="gpt2"`: every `W_*` drawn from $\mathcal N(0,\sigma^2)$ with $\sigma = 0.8/\sqrt{d_{model}}$ ($0.1$ for Mess3, $\approx 0.0707$ for RRXOR); biases 0; LN $w=1$, $b=0$ | same | TL v1.17 `HookedTransformerConfig.py` L188, L195–196, L244–246; `HookedTransformer._init_weights_gpt2` L1383–1389; `components.py` LN/bias constructors |

I listed the state-dict keys of `examples/models/{mess3/629209600,rrxor/509376000}.pt` to confirm these. The checkpoint sizes (about 596 kB and 2.7 MB) match roughly 142k and 655k fp32 parameters.

**Paper A.6 describes only the Mess3 model.** The RRXOR model is twice as wide and has 4 heads. The paper does not mention this.

---

## 2. Checkpoints shown in Fig. 6A

`Figure6.ipynb` cell 37 ("Figure 6 recreation", which saves `mess3_simplex_details.pdf`; line 79) and cell 38 (the zoomed version) use:

```python
model_checkpoints = [6400, #64000, 217600,
                        915200, 3187200, 629209600]
```

| checkpoint (input tokens) | epochs | SGD steps | sequences |
|---|---|---|---|
| 6,400 | 1 | 10 | 640 |
| 915,200 | 143 | 1,430 | 91,520 |
| 3,187,200 | 498 | 4,980 | 318,720 |
| 629,209,600 | 98,314 | 983,140 | ≈ 62.9 M |

An earlier exploratory cell used `[64000, 640000, 3187200, 629209600]` (cell 28, line 4). Its printed in-sample MSEs are 0.01182, 0.00841, 0.00248 and 0.000386 (cell 35 output). The last value matches paper Fig. S1's "0.0004". I found no record in the repo of why 915,200 and 3,187,200 were picked. `mess3_simplex.ipynb` cell 6 picks checkpoints whose val-loss levels are spaced exponentially between the minimum and maximum, which may be the method, but the token counts it selected were not printed.

---

## 3. Probe dataset

**Mess3 (Fig. 6)**, `Figure6.ipynb` cells 11–23:

- **Enumeration, not sampling.** The mixed-state tree is built to depth $n_{ctx}+1=11$ from the stationary distribution (cell 11; `process/Process.py` L152–171 keeps only emissions with nonzero probability). The inputs are all tree paths of length exactly 10: `transformer_inputs = [x for x in tree_paths if len(x) == n_ctx]` (cell 17, line 3). For Mess3 that is all $3^{10} = 59{,}049$ sequences (cell 19 output: beliefs `[59049, 10, 3]`).
- **Every context position is used.** The belief at position $j$ is the belief after the prefix `inputs[i, :j+1]`, i.e. after seeing token $j$ (`analysis/activation_analysis.py` L39–45). The empty-context prior is not included. Beliefs are rounded to 5 decimals (L43).
- **Duplicates are not merged.** The regression runs on all $59{,}049 \times 10 = 590{,}490$ (sequence, position) rows (cell 22, lines 15–20). A prefix of length $k$ therefore appears $3^{10-k}$ times, once per sequence that extends it. The data are effectively uniform over length-10 sequences, so short prefixes carry heavy multiplicity. The notebook counts unique beliefs (237,844 of 265,720 tree nodes, cell 14) only to build an index.
- **No probability weighting.** `sklearn.linear_model.LinearRegression().fit(X, Y)` is called without `sample_weight` (cell 22, lines 19–20). Every sequence counts equally whatever its probability under the process.
- **Layer.** Fig. 6 uses `blocks.3.hook_resid_post`, the final residual stream before `ln_final` (cell 23, line 3, and all later cells). Fig. S1 compares this with `ln_final.hook_normalized`.

**RRXOR (Fig. 7)**, `Figure7.ipynb` cells 2–3: the construction is the same. Because the tree keeps only positive-probability paths, there are **436** valid length-10 sequences, giving **4,360** (sequence, position) rows. The cell 6 output, 9,502,620 pairs, equals $\binom{4360}{2}$. There are 36 unique beliefs among 1,723 tree nodes (cell 2 output). Again there is no deduplication and no weighting.

---

## 4. MSE, shuffle control, cross-validation

### Fig. 6D (Mess3), `Figure6.ipynb` cells 32–38

- **MSE** is `calculate_error(true, pred) = ((true - pred)**2).mean()` (cell 34, lines 10–11). It averages over sequences × positions × **belief components**, so it equals $\frac{1}{|S|}$ times the mean squared Euclidean error, with $|S|=3$. It is not normalized by variance (it is not $1-R^2$), not weighted, and computed **in-sample** for the per-checkpoint bars (cell 37, lines 56–76).
- **Cross-validation** (`train_test_split_transformer_input_beliefs`, cell 32, lines 9–43, with `test_size=0.8`) splits **by sequence**. A random 20% of the 59,049 sequences (11,809), with all 10 positions each, trains the regression, and the other 80% (47,240 sequences, confirmed by the output `torch.Size([47240, 10, 64])`) is used for evaluation and plotting. The paper's phrase "20% of input-activation pairs" is therefore 20% of sequences. Short prefixes appear in both splits, because every length-$k$ prefix is shared by many sequences. The CV MSE is computed on the test split only (cell 34, lines 13–21).
- **Shuffle control** (cell 32, lines 1–6; cell 34, lines 23–30): one `torch.randperm` permutes the **flattened (sequence × position) belief rows**. The regression is fit from the unshuffled activations to the shuffled beliefs on all data, and its predictions are scored against the **unshuffled true beliefs**. The predictions collapse to the mean belief, which is the simplex-centre blob in the inset.
- **Repetitions**: the code sets `N_cross = N_shuff = 1000` (cell 34, lines 33–34), consistent with paper A.7. The saved output, however, shows `10/10` iterations, so the stored notebook run used 10. The bar chart plots `np.mean(errors_cv)` and `np.mean(errors_shuff)` as single values (cell 37, line 145). With one value per bar, `sns.barplot(..., ci='sd')` draws no meaningful error bars. Two x-limits exist: `[0, 0.02]` (cell 37, line 162) and a zoomed view near `0.10–0.12` (cell 38, lines 156–157).

### Fig. 7E (RRXOR), `Figure7.ipynb` cells 7–9

- One regression per activation set, fit **in-sample on all 4,360 rows** with no CV (cell 8, lines 6–8). The per-row error is `np.mean((gt - pred)**2)` over the 5 belief components (line 33). The plotted value is the **mean over rows**, and the error bar is the **SEM over rows** (cell 9, lines 68–69).
- The x-axis entries are `blocks.0.hook_resid_pre` ("Embed"), `blocks.{0..3}.hook_resid_post` ("Layer 1–4"), `ln_final.hook_normalized`, and "Concat", the concatenation of those six, $6 \times 128 = 768$ dimensions (cell 7, lines 4–5; cell 8, lines 40–41; labels at cell 9, line 73).
- The paper's Fig. 7E also has Mess3 bars. **No code for the Mess3 version of Fig. 7E or Fig. 7D exists** anywhere in the repo's history (searched all branches; `Figure7_old.ipynb` and `paper_analysis.py`@f2466b7 also cover RRXOR only).

---

## 5. Fig. 7: 2D projection and the next-token-distance comparison

### 2D projection of the 4-simplex (Fig. 7B/C)

- `PCA(n_components=3)` is fit on the **36 unique ground-truth belief vectors**, each counted once, unweighted (`Figure7.ipynb` cell 9, lines 102–116; same in cell 4).
- The plot shows **PC1 against PC3** (`beliefs_pca[:, 0]` and `[:, 2]`, cell 9, lines 110 and 131), not PC1 against PC2.
- Regression predictions in belief space (5-d) are projected with the **same** PCA (cell 3, line 79). Small dots are the individual (sequence, position) predictions (alpha 0.05). Large dots are the **mean of the projected predictions** over all rows that share a ground-truth belief index (cell 9, lines 125–134). Colours come from `colorcet.glasbey_bw_minc_20_maxl_70`, indexed by belief id, and axes are fixed to $[-0.85, 0.85]$.
- **Activations used for 7C**: `torch.concatenate(list(activations.values()))` over every hook whose name contains `resid` (cell 3, lines 38 and 73), i.e. `blocks.{0..3}.hook_resid_{pre,mid,post}`. That is 12 hooks × 128 = **1,536 dims**, and it double-counts `resid_post[i] = resid_pre[i+1]`. This differs from the six-hook "Concat" in 7E. (A 2026 commit on `main`, `574d0a3`, changed the feature set in `rrxor.ipynb`/`rrxor_simplex.ipynb` but not `Figure7.ipynb`.)

### Next-token-distance comparison (Fig. 7D)

- **Ground-truth next-token distribution** for each belief $b$: $p(x) = \sum_{s,s'} b_s\,T^{(x)}_{s s'}$, computed by `np.einsum('esd,s->e', T, b)` (cell 5, lines 1–6). It is looked up by the belief rounded to 5 decimals (lines 10–21).
- One row is built per (sequence, position), 4,360 rows in all, holding the ground-truth belief (5-d), the next-token distribution (2-d), and the **regression-predicted belief** (5-d) from the 12-hook concat fit of cell 3 (cell 5, lines 47–63).
- `scipy.spatial.distance.cdist(..., 'euclidean')` is computed for each quantity, and the **upper triangle without the diagonal** is kept: **9,502,620 pairs** over all rows. Duplicate beliefs are not merged, so many pairs have a ground-truth distance of 0 (cell 6).
- The plot is `hist2d(x, y, bins=25, density=True)` with x = ground-truth belief distance (left panel) or ground-truth next-token distance (right panel), and y = **distance between predicted beliefs** (not raw activations). A line is fit with `np.polyfit(x, y, 1)`, and the reported $R^2$ is the squared Pearson correlation, `np.corrcoef(x, y)[0,1]**2` (cell 9, lines 21–52).

---

## 6. Hyperparameters that differ between Mess3 and RRXOR

| | Mess3 | RRXOR |
|---|---|---|
| process params | `mess3(.05, .85)` (run_sweeps_mess3.py L47); the paper's A.3 matrices match | `random_random_xor()` with $p_{R1}=p_{R2}=0.5$ |
| `d_model` / `d_mlp` | 64 / 256 | 128 / 512 |
| `n_heads` × `d_head` | 1 × 8 | 4 × 16 |
| `d_vocab` | 3 | 2 |
| `n_iters` (steps per epoch, i.e. per checkpoint) | 10 | 25 |
| `num_epochs` (cap) | 1,000,000 | 150,000,000 |
| steps actually used | 983,140 | 795,900 |
| init $\sigma$ | 0.1 | $\approx 0.0707$ |
| probe features | `blocks.3.hook_resid_post` only | concat of all `resid` hooks (7C) or the per-layer and six-hook concat (7E) |
| things that are the **same** | SGD, lr 0.01, wd 0, batch 64, $n_{ctx}=10$, 4 layers, pre-LN, learned pos-emb, ReLU, seed 42, no BOS, no LR schedule | |

The two legacy scripts differ in only three places (`diff run_sweeps_mess3.py run_sweeps_RRXOR.py`): the YAML path, the Mess3 constructor arguments, and the zero-weight row filtering, which does not change the maths.

---

## Caveats and open questions

- **The RRXOR run predates the legacy snapshot.** Its val log has `_timestamp` ≈ 1.7087e9 (Feb 2024), while the legacy files were committed in May 2024 and the Mess3 run started at ≈ 1.7143e9 (late Apr 2024). The RRXOR script that ran may have differed slightly from `run_sweeps_RRXOR.py` as committed. The config keys and the 16,000 tokens per epoch ($25\cdot 64\cdot 10$) are consistent with it.
- **Not determinable from the repo**: the final RRXOR loss; the exact TransformerLens version; why checkpoints 915,200 and 3,187,200 were chosen; whether 629,209,600 really has the minimum val loss; the Mess3 code for Figs. 7D/7E; and the Fig. S2 data, which are on S3/W&B.
- **About the 2026 commits on `main`** (`cf0ef3b`, `574d0a3`): they fix bugs in the *newer* `train.py` (the last position was not trained, and windows were phase-locked) and say that the paper models came from the legacy scripts and are not affected. The legacy code read above confirms that every position is trained and every window starts at the stationary distribution.
