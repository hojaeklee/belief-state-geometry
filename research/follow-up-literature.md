# Follow-up literature to Shai et al. 2024 (arXiv 2405.15943)

Question: which follow-ups to "Transformers Represent Belief State Geometry in their Residual Stream" have already been published, so that a small new experiment in this repo adds something rather than duplicating one?

Compiled 2026-12-21. Sources: Semantic Scholar inbound citations (107 citing papers as of this date, via Paperpile), alphaXiv search and full text, LessWrong / Simplex blog posts. Each claim below cites the paper it comes from. arXiv ids that start with `26xx` are 2026 preprints.

Compute target for the "open" column: one RTX 3080 (16 GB), about 1 hour per run, a ~4-layer transformer with $d_\text{model}=64$.

## Summary table

| # | Candidate | Done? | By whom | What's still open |
|---|---|---|---|---|
| 1 | Residual stream narrower than the belief simplex / compressed beliefs | Partly | Shai et al. 2602.02385 (factored reps); Ehrlich et al. 2611.02047 (width sweep); Riechers et al. 2507.07432 (minimal generators); LGOICOUR LessWrong post (Jun 2026) | No one has swept $d_\text{model}$ *below* the belief-simplex dimension of a single non-factorable process and compared the learned geometry to an optimal lossy compression |
| 2 | Geometry over training vs rate-distortion predictions | Training-dynamics part done; rate-distortion part not | Farrugia-Roberts 2606.01302; Shai et al. 2602.02385; Riechers et al. 2507.07432 | No quantitative rate-distortion (RD) or information-bottleneck prediction of the training trajectory has been tested anywhere |
| 3 | Non-ergodic mixtures / in-context identification of the process | Done (loss, geometry, LLMs) | Riechers et al. 2505.18373; Ray, Riechers, Shai (Simplex blog, Sep 2026); Balcells et al. 2609.17376 | Mixtures whose components share structure; a growing number of components (power-law regime) and the geometry there; when the "telescoping cones" form per layer |
| 4 | Multi-token prediction (MTP) and where the geometry sits in depth | Not done | none found | All of it: the 2024 paper's prediction (same geometry, different spread across layers) is untested |
| 5 | Other architectures | RNN/LSTM/GRU done; SSMs, linear attention, attention-only not done | Riechers et al. 2507.07432; Shai et al. 2602.02385 App. D.4; Riechers et al. 2505.18373; Brenner et al. 2603.16689; Piotrowski et al. 2502.01954 (heads/layers) | Mamba / S4 / linear-attention / attention-only on Mess3, RRXOR or mixtures; whether an SSM drops defunct information that a transformer keeps |
| 6a | Mechanism of the fractal (constrained belief updates) | Done | Piotrowski, Riechers, Filan, Shai 2502.01954 (ICML 2025) | Multi-layer models, and processes other than Mess3 (RRXOR only in a LessWrong post) |
| 6b | Quantum / post-quantum GHMMs | Done | Riechers, Elliott, Shai 2507.07432 | Quantum processes with $d_\text{model}$ narrower than the classical approximation |
| 6c | Factored worlds | Done | Shai et al. 2602.02385; Ehrlich et al. 2611.02047 | Factored processes under an MTP objective; factoring in SSMs |
| 6d | Belief geometry in LLMs / natural language | Done (preliminary) | Balcells et al. 2609.17376; Jerpelea 2608.26887; Aggarwal et al. 2512.23752 | Out of scope for this GPU |
| 6e | SAEs on these toy models | Done (one paper) | Levinson 2604.02685 | Whether SAE latents tile the simplex or recover it, measured systematically against ground truth on Mess3 / mixtures |
| 6f | Scaling and long training | Done (one setup) | Farrugia-Roberts 2606.01302 | Scaling with parameters ($d_\text{model}$, layers), named there as future work |

## 1. Narrow residual stream / compressed belief representations

The 2024 paper used $d_\text{model}=64$ for processes whose belief simplex has at most a few dimensions. Whether a model *narrower* than the belief simplex learns a compressed version was left open (§4.2, §4.4).

What has been done:

- **Transformers learn factored representations**, Shai, Amdahl-Culleton, Christensen, Bigelow, Rosas, Boyd, Alt, Ray, Riechers, arXiv 2602.02385, 2 Feb 2026. They train on 5 parallel factors (3 Mess3, 2 Bloch Walk) whose joint simplex has 242 dimensions and whose factored form has 10. Models use the factored representation (effective dimension about 10 to 11 at 95% CEV). The paper says "we train on models of capacities both above and below the dimensions required to represent the full joint geometry", but the main text uses $d_\text{model}=120$ (and 480 in App. D.3). With noise $\varepsilon>0$ the factored form becomes lossy; models first collapse to it and then slowly add dimensions as $\varepsilon$ grows (§4.3, App. C.4). This is the closest existing result to a "compression under pressure" experiment, but the pressure comes from the inductive bias, not from a hard width limit.
- **Beliefs in feedback**, Ehrlich, Baltieri, Rosas, Boyd, arXiv 2611.02047, 1 Nov 2026. App. J sweeps $d_\text{model}\in\{60,120,240\}$ and finds the effective rank "tracks the process, not the width". All widths are above the needed dimension. Coarse-graining a factorable process forces a higher-dimensional (about 22-dim vs 8-dim) entangled belief state, and the trained models follow (§4.3, App. M).
- **Neural networks leverage nominally quantum and post-quantum representations**, Riechers, Elliott, Shai, arXiv 2507.07432, Jul 2025. Networks represent beliefs over the *minimal* generator (quantum or post-quantum), which is lower-dimensional than any classical HMM, so they compress relative to the classical description. All models have width 64.
- **"Toy transformers may represent belief-state geometry optimally but not minimally"**, LGOICOUR, LessWrong, 24 Jun 2026 (https://www.lesswrong.com/posts/vzav5kfbRCDQyEB8v). Information about a "coin" that has stopped mattering stays linearly decodable. Narrowing the residual stream alone did not make the model forget it (attention can recompute it from context). With narrow widths and many defunct coins, the oldest coins are dropped first. Model sizes are not stated.
- Simplex's July 2025 progress report lists a hackathon project on "model-capacity constraints on belief representations" (https://www.lesswrong.com/posts/fhkurwqhjZopx8DKK). I did not find a write-up of it.

Open: a clean sweep of $d_\text{model}$ (or a bottleneck layer) *below* the belief-simplex dimension of one non-factorable process. Good candidates: RRXOR (36 belief states), a non-ergodic mixture of $K$ Mess3 components (simplex dimension $3K-1$), or Mess3 with a 1-dim bottleneck. Then compare the learned geometry against (a) the best $k$-dim linear projection of the belief states, (b) the loss-optimal $k$-dim compression, and (c) a rate-distortion prediction. Not done anywhere.

## 2. Geometry over training vs rate-distortion

The 2024 paper (§4.4) proposed adapting rate-distortion theory to the belief simplex to predict how activation geometry evolves during training.

What has been done (training dynamics only):

- **Structure and Scale in Simplicial Sequence Modelling**, Farrugia-Roberts, arXiv 2606.01302, 31 May 2026 (HiLD workshop). Mess3 ($\alpha=0.85$, $x=0.05$), 4 layers, one head of width 8, MLP width 256, 16 seeds for $10^7$ steps and one run for $10^8$. Excess loss and linear-probe loss both fall roughly as power laws. Probe loss is *non-monotonic* after about $10^7$ steps (power law, then dip, then plateau), explained by a toy model in which the network converges to a realisable representation $\alpha \neq$ the Bayesian $\beta$. Future work listed: scaling with $d_\text{model}$ and layers, and causal links between the representation and loss trends.
- Shai et al. 2602.02385: early in training the effective dimension drops *below* the factored dimension and then rises to it; noisy processes show "collapse first, expand later".
- Riechers et al. 2507.07432 Fig. 3: RMSE to the quantum belief geometry falls with training and validation loss; RMSE to the classical approximation does not.
- Ehrlich et al. 2611.02047 Fig. 9: probe $R^2$ already $\geq 0.83$ at initialization, refining to $\geq 0.998$.

Not found: any paper that computes a rate-distortion or information-bottleneck curve on the mixed-state presentation and tests it against the training trajectory (search on alphaXiv, Semantic Scholar citations and the web; Simplex's July 2025 report does not mention it either). This is open.

## 3. Non-ergodic mixtures / in-context identification

- **Next-token pretraining implies in-context learning**, Riechers, Bigelow, Alt, Shai, arXiv 2505.18373, May 2025. Theory plus small transformers and RNNs. Non-ergodic data (e.g. "Two Biased Coins", "Wonka–Dursley") forces hierarchical belief updating over component and hidden state. Reproduces the induction-head "bump" in training loss and power-law in-context loss for many components. Mostly about *loss*, not geometry.
- **The Geometry of Nonergodic Composition**, Ray, Riechers, Shai, Simplex blog / LessWrong, 10 Sep 2026 (https://www.lesswrong.com/posts/JfJ4WTRHmooPBWRFv). A 50/50 block-diagonal mixture of two Mess3s, 4-layer transformer. Predicted geometry: two "telescoping cones" in the 5-simplex, each scaled by the posterior on its component; it is linearly recovered with $R^2 \approx 0.985$ (0.45 for an untrained net). Cones appear early in training. Open questions raised in the post and comments: shared structure across components (common core plus differences), the continuum "bag of infinitely many coins" limit (store beliefs vs running counts), and sparse multi-dim features vs SAEs. No arXiv paper found.
- **Large Language Models Develop Belief State Geometry In-Context**, Balcells, Lee, Rastogi, …, Shai, Poncini, arXiv 2609.17376, Sep 2026. Six open LLMs prompted with data from 40 HMMs: belief states are linearly decodable (peak $R^2$ 0.83 to 0.99), and patching / steering along the probe subspace is causal. This is in-context identification of an *unseen* process.
- Related: D'Angelo & Flammarion, "Transformers Learn Latent Mixture Models In-Context via Mirror Descent", arXiv 2604.10848 (2026). Aswadi, Ma, Wei, "What does a Bayes-filtered transformer believe?", arXiv 2607.17060 (2026), recovers the implicit prior/posterior over latent tasks.

Open: mixtures where components share a core; how the cone geometry is distributed across layers and when it forms; geometry as $K$ grows into the power-law regime; out-of-distribution components (a Mess3 parameter not seen in training).

## 4. Multi-token prediction

The 2024 paper's discussion predicts that MTP keeps the same belief structure but changes how it is spread across layers. Searches (alphaXiv, Semantic Scholar citations, web) found **no** experiment testing this on HMM / belief-geometry setups. MTP papers in 2026 (e.g. "Multi-Token Prediction Done Right", arXiv 2610.38331) are about LLM pretraining, not belief geometry. Two papers on "state–prediction separation" (arXiv 2609.03807, 2611.36917) touch the same question of what the hidden state stores versus what it predicts, but not on HMMs. **Open and cheap.**

## 5. Other architectures

- Riechers et al. 2507.07432 (Jul 2025): transformer, LSTM, GRU and vanilla RNN (all 4 layers, width 64) on Mess3, Bloch Walk, FRDN and Moon. All learn the minimal belief geometry; pairwise-cosine $R^2$ is 0.99 to 1.00 for transformers and LSTMs. Code: `adamimos/epsilon-transformers` branch `quantum-public`; checkpoints at HF `SimplexAI/quantum-representations`.
- Shai et al. 2602.02385 App. D.4: RNNs replicate factoring at width 32. LSTMs, and RNNs at width 64, are "smoother" (about 16 dims vs 10). "Whether the differences in architectures are due to training dynamics or inductive bias remains an open question."
- Riechers et al. 2505.18373: an RNN also shows the induction-style phase transition on Wonka–Dursley.
- Keenan Pepper, "RNNs represent belief state geometry in their hidden states", Apart/PIBBSS/Simplex hackathon, Jun 2024 (cited in 2507.07432).
- Brenner, Knösche, Scherf, "Emergent World Models in Grid Walkers", arXiv 2603.16689 (Mar 2026): RNNs solve a grid-walk task but organise computation differently. Replacing attention by recurrences shows that the post-attention code depends on *linear* aggregation of moves.
- Piotrowski et al. 2502.01954: one attention head cannot represent negative-eigenvalue (oscillatory) dynamics, because attention weights are non-negative. Larger $x$ in Mess3 needs multiple heads. Validation loss is reported across layer/head counts.

Not found: Mamba / S4 / linear attention / attention-only transformers analysed for belief geometry on Mess3, RRXOR or mixtures (alphaXiv searches return only generic SSM-vs-transformer geometry papers, e.g. 2609.08692 on LLMs). LGOICOUR explicitly suggests an SSM test: does a model that cannot re-read context drop defunct belief information? **Open.**

## 6. Other notable follow-ups

- **Constrained belief updates explain geometric structures in transformer representations**, Piotrowski, Riechers, Filan, Shai, arXiv 2502.01954 (ICML 2025). Explains the fractal mechanistically: attention approximates Bayesian updates under a parallel constraint, with attention decaying as $(1-3x)^{d}$ (fit $R^2=0.95$), OV vectors per token parallel, and post-attention / pre-MLP activations forming a *different* predicted fractal that the MLP maps to the belief geometry. The main analysis uses one layer. A LessWrong post extends it to RRXOR (https://www.lesswrong.com/posts/BRiQ6Mn5HKc5SoyY3).
- **Quantum / post-quantum GHMMs**: Riechers et al. 2507.07432 (above). The Bloch Walk (one qubit, no finite HMM) and Moon (post-quantum) processes are linearly represented.
- **Factored worlds**: Shai et al. 2602.02385; Ehrlich et al. 2611.02047 (interacting agents, causal belief patching closes about 98% of the KL gap, linear-in-$N$ dimension). Boyd et al., "From monoliths to modules", arXiv 2512.02193 (theory).
- **LLMs and natural text**: Balcells et al. 2609.17376 (above). Jerpelea, "Planting a Latent Variable in Natural-Looking Text", arXiv 2608.26887 (a small transformer on LLM-written text with a planted ring Markov chain tracks the posterior and lays the 8 states out on a ring). Aggarwal, Dalal, Misra, "Geometric Scaling of Bayesian Inference in LLMs", arXiv 2512.23752, and "The Bayesian Geometry of Transformer Attention", arXiv 2512.22471 ("wind tunnel" setups).
- **SAEs**: Levinson, "Finding Belief Geometries with Sparse Autoencoders", arXiv 2604.02685 (Apr 2026). The pipeline (SAE, then $k$-subspace clustering, then AANet simplex fitting) is validated on a transformer trained on a multipartite HMM and then applied to Gemma-2-9B. The central difficulty raised is telling genuine belief encoding from "tiling artifacts".
- **Scaling**: Farrugia-Roberts 2606.01302 (above).
- **Benchmarks / tests of state abstractions**: Abdullah, "Markovian Circuit Tracing", arXiv 2605.20824 (4-state HMMs, transition recovery collapses as observability gets harder). Baris, "You Spin Me Round (Twice): The Topology of Prediction", arXiv 2612.22895 (the representation follows the forecast's topology, not the world's).
- **Theory**: Cifuentes, "Approximate Homomorphisms and Convergent Representations in Transducers", arXiv 2608.20428 (when predictive representations are stable under perturbation).

## Candidate new experiments that fit one RTX 3080, ~1 h per run

Ranked by novelty and fit.

1. **Bottleneck sweep vs optimal lossy compression (candidates 1 and 2 together).** Train on a process whose belief simplex dimension is above the bottleneck: a non-ergodic mixture of $K=2$ to 4 Mess3s (simplex dimension $3K-1 = 5$ to 11), or RRXOR. Sweep $d_\text{model}$ (or insert a width-$k$ bottleneck before the unembedding) from 1 up past the simplex dimension. For each $k$, compute the loss-optimal $k$-dim compression of the belief states (e.g. PCA of belief states, plus a loss-weighted / information-bottleneck solution on the mixed-state presentation) and test whether the learned geometry matches it, and whether loss vs $k$ follows the predicted RD curve. Then track the same models over training to see whether they move along the RD frontier. No paper does either part. Runs are tiny (minutes each).
2. **Multi-token prediction and depth (candidate 4).** Same 4-layer, $d_\text{model}=64$ model; train with 1-, 2- and 3-token-ahead heads (shared trunk or separate unembeddings) on Mess3 and RRXOR. Probe each layer for belief states and compare where the geometry concentrates. RRXOR is the interesting case, since the 2024 paper found its geometry spread across layers under next-token prediction. Fully open, and cheap.
3. **SSM / linear-attention / attention-only on Mess3 and mixtures (candidate 5).** Train a small Mamba (or S4D / linear-attention) model and an attention-only transformer with matched width. Measure (a) the belief-geometry RMSE vs Riechers et al. 2507.07432's transformer/LSTM numbers, (b) the Piotrowski et al. prediction that a single non-negative attention head fails for large $x$, and whether an SSM avoids that, and (c) LGOICOUR's defunct-coin test (does an SSM forget information that a transformer keeps decodable?). Open; the comparison numbers and checkpoints for the baselines are public.

Further open ideas that fit:

- Mixtures with a shared core (two Mess3s differing only in $x$, or in one row of the transition matrix): does the geometry share subspaces? (raised by Arditi / Michaud in the nonergodic-composition comments).
- Out-of-distribution in-context identification: train on a family of Mess3 parameters, test on held-out parameters, and probe whether the residual stream interpolates belief geometry (a toy version of 2609.17376).
- Long-training non-monotonic probe loss (Farrugia-Roberts) at $d_\text{model}=64$ and other widths: does the dip or plateau move with width? This is his stated future work. At 1 h per run, use fewer steps than his $10^7$ to $10^8$, so check whether the dip appears within budget first.
- SAE on the Mess3 or mixture residual stream with ground-truth beliefs: quantify "tiling" vs genuine simplex recovery, the failure mode Levinson flagged.
- Multi-layer constrained-belief-update analysis (Piotrowski et al. analysed one layer): do later attention layers implement further constrained updates?

## Sources

- Shai et al. 2024, arXiv 2405.15943, https://arxiv.org/abs/2405.15943
- Piotrowski et al. 2025, arXiv 2502.01954, https://arxiv.org/abs/2502.01954
- Riechers et al. 2025, arXiv 2505.18373, https://arxiv.org/abs/2505.18373
- Riechers, Elliott, Shai 2025, arXiv 2507.07432, https://arxiv.org/abs/2507.07432
- Shai et al. 2026, arXiv 2602.02385, https://arxiv.org/abs/2602.02385
- Ehrlich et al. 2026, arXiv 2611.02047, https://arxiv.org/abs/2611.02047
- Farrugia-Roberts 2026, arXiv 2606.01302, https://arxiv.org/abs/2606.01302
- Balcells et al. 2026, arXiv 2609.17376, https://arxiv.org/abs/2609.17376
- Levinson 2026, arXiv 2604.02685, https://arxiv.org/abs/2604.02685
- Jerpelea 2026, arXiv 2608.26887, https://arxiv.org/abs/2608.26887
- Brenner et al. 2026, arXiv 2603.16689, https://arxiv.org/abs/2603.16689
- Aggarwal et al. 2025, arXiv 2512.23752, https://arxiv.org/abs/2512.23752
- D'Angelo & Flammarion 2026, arXiv 2604.10848, https://arxiv.org/abs/2604.10848
- Aswadi et al. 2026, arXiv 2607.17060, https://arxiv.org/abs/2607.17060
- Abdullah 2026, arXiv 2605.20824, https://arxiv.org/abs/2605.20824
- Baris 2026, arXiv 2612.22895, https://arxiv.org/abs/2612.22895
- Ray, Riechers, Shai 2026, "The Geometry of Nonergodic Composition", https://www.lesswrong.com/posts/JfJ4WTRHmooPBWRFv
- LGOICOUR 2026, "Toy transformers may represent belief-state geometry optimally but not minimally", https://www.lesswrong.com/posts/vzav5kfbRCDQyEB8v
- Simplex Progress Report, July 2025, https://www.lesswrong.com/posts/fhkurwqhjZopx8DKK
- RRXOR constrained-belief-update post, https://www.lesswrong.com/posts/BRiQ6Mn5HKc5SoyY3
