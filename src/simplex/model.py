r"""The transformer of Shai et al. (2024), matching their TransformerLens reference.

Pre-LayerNorm blocks with learnable LayerNorm weight and bias, learned absolute
position embeddings, biases everywhere, a ReLU MLP and causal attention. Weights
start at $\mathcal N(0, (0.8/\sqrt{d_{model}})^2)$ and biases at zero.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TransformerConfig:
    """Shape of the transformer; the defaults are the paper's Mess3 model."""

    d_vocab: int
    n_ctx: int = 10
    n_layers: int = 4
    n_heads: int = 1
    d_model: int = 64
    d_head: int = 8
    d_mlp: int = 256


class Attention(nn.Module):
    """Causal multi-head self-attention."""

    mask: torch.Tensor

    def __init__(self, config: TransformerConfig) -> None:
        """Create the query, key, value and output projections."""
        super().__init__()
        self.n_heads, self.d_head = config.n_heads, config.d_head
        width = config.n_heads * config.d_head
        self.qkv = nn.Linear(config.d_model, 3 * width)
        self.out = nn.Linear(width, config.d_model)
        mask = torch.ones(config.n_ctx, config.n_ctx, dtype=torch.bool).tril()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend over earlier positions of `x`, shape `(B, L, d_model)`."""
        B, L, _ = x.shape
        q, k, v = (
            t.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.mask[:L, :L], float("-inf"))
        z = scores.softmax(dim=-1) @ v
        return self.out(z.transpose(1, 2).reshape(B, L, -1))


class Block(nn.Module):
    """One pre-LayerNorm transformer block: attention, then a ReLU MLP."""

    def __init__(self, config: TransformerConfig) -> None:
        """Create the block's LayerNorms, attention and MLP."""
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = Attention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_mlp),
            nn.ReLU(),
            nn.Linear(config.d_mlp, config.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the residual stream after this block."""
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """A causal transformer that also returns its residual streams."""

    def __init__(self, config: TransformerConfig) -> None:
        """Create the model and apply the GPT-2 initialization."""
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.d_vocab, config.d_model)
        self.pos = nn.Embedding(config.n_ctx, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.ln_final = nn.LayerNorm(config.d_model)
        self.unembed = nn.Linear(config.d_model, config.d_vocab)
        std = 0.8 / math.sqrt(config.d_model)
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=std)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model on `tokens` of shape `(B, L)`.

        Returns:
            Logits of shape `(B, L, d_vocab)`, and the residual streams of shape
            `(n_layers + 1, B, L, d_model)`: after the embedding, then after each
            block. The last one is the final residual stream, before `ln_final`.
        """
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) + self.pos(positions)
        resid = [x]
        for block in self.blocks:
            x = block(x)
            resid.append(x)
        return self.unembed(self.ln_final(x)), torch.stack(resid)
