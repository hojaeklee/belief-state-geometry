# Belief State Geometry

Reproducing Shai et al., *Transformers Represent Belief State Geometry in their
Residual Stream* (NeurIPS 2024): the geometry an optimal predictor must hold about a
hidden process, and whether a trained network holds it.

## Processes

**Process**:
A stationary source of token sequences, such as Z1R or Mess3.
_Avoid_: dataset, task

**Generator**:
The edge-emitting hidden Markov model that defines a process: hidden states plus one
token-labelled transition matrix $T^{(x)}_{ij} = \Pr(x, s_j \mid s_i)$ per token.
_Avoid_: HMM (when the specific process presentation is meant), world model

**Hidden state**:
A state of the generator, never observed directly.
_Avoid_: latent, node

**Z1R**:
The Zero-One-Random process: a three-state generator that emits `0`, then `1`, then a
fair coin flip, and repeats.

**Mess3**:
A three-token, three-state process with parameters $(x, \alpha)$ whose belief state
geometry is a fractal; Figure 1 uses $x = 0.15$, $\alpha = 0.6$.

## Beliefs

**Belief state**:
A probability distribution $\eta$ over the generator's hidden states, held by an
optimal observer after seeing a sequence of tokens.
_Avoid_: mixed state (outside citations), hidden state

**Mixed-State Presentation (MSP)**:
The belief states together with the Bayesian update
$\eta' = \eta T^{(x)} / (\eta T^{(x)} \mathbf{1})$ that moves between them.

**Belief state geometry**:
The set of belief states drawn in the probability simplex: the theory's prediction of
what a good predictor represents.
_Avoid_: internal geometry, fractal (unless the geometry is one)

**Probe**:
The affine map $b \approx Wa + c$ from a network's activations to belief states,
fitted by least squares.
_Avoid_: linear probe (when the bias matters), decoder (for the probe)

**Probed geometry**:
A network's activations mapped into the simplex by the probe: what the network
actually represents.
_Avoid_: learned belief states, model geometry

## Training

**Optimal loss**:
The cross-entropy of the optimal predictor: the average entropy of the next-token
distributions predicted from belief states, over the context positions trained on.
_Avoid_: entropy rate (it is the limit at infinite context), baseline loss

**Excess loss**:
A network's loss minus the optimal loss.
_Avoid_: regret, gap

**Relative excess**:
The excess loss as a fraction of the optimal loss: how far from optimal a network
predicts.
_Avoid_: relative loss
