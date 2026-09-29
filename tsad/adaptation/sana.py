"""SANA: the side-network CANDI trains while the detector itself stays frozen.

Port of the `TCN_iTrans` variant of `SANA` in
`reference/CANDI/tta/candi/adapter_candi.py:15-101`, which is what the CANDI paper
describes: a temporal convolution embeds each variable's window on its own, an
inter-variable attention layer (iTransformer-style, one token per variable) mixes them, and
a per-variable projection maps each token back to a window. The output is scaled by
`tanh(gating)` with a learned per-variable gate.

Sizes are CANDI's defaults (`reference/CANDI/config.py:133-141`); no SMD script overrides
them. Parameter names mirror the reference module by module, so its weights load into this
one unchanged - that is how `tests/test_candi.py` checks the port against CANDI's own class.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 512
N_HEADS = 8
D_FF = 512


class _TemporalEmbedding(nn.Module):
    """One variable's window (B, 1, L) -> (B, D): Conv1d(k=3) + ReLU, averaged over time
    (`adapter_candi.py:15-44`, one layer, so dilation 1 and padding 1)."""

    def __init__(self):
        super().__init__()
        self.tcn = nn.Sequential(nn.Conv1d(1, D_MODEL, kernel_size=3, padding=1), nn.ReLU())

    def forward(self, x):
        return self.tcn(x).mean(dim=2)


class _Attention(nn.Module):
    """Full multi-head self-attention, no mask
    (`reference/CANDI/layers/SelfAttention_Family.py`, `AttentionLayer` + `FullAttention`)."""

    def __init__(self):
        super().__init__()
        self.query_projection = nn.Linear(D_MODEL, D_MODEL)
        self.key_projection = nn.Linear(D_MODEL, D_MODEL)
        self.value_projection = nn.Linear(D_MODEL, D_MODEL)
        self.out_projection = nn.Linear(D_MODEL, D_MODEL)

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = (proj(x).view(B, N, N_HEADS, -1).transpose(1, 2)
                   for proj in (self.query_projection, self.key_projection, self.value_projection))
        out = F.scaled_dot_product_attention(q, k, v)            # (B, H, N, D/H)
        return self.out_projection(out.transpose(1, 2).reshape(B, N, D_MODEL))


class _EncoderLayer(nn.Module):
    """Post-norm encoder layer with a GELU feed-forward written as 1x1 convolutions, dropout 0
    (`reference/CANDI/layers/Transformer_EncDec.py`, `EncoderLayer`)."""

    def __init__(self):
        super().__init__()
        self.attention = _Attention()
        self.conv1 = nn.Conv1d(D_MODEL, D_FF, kernel_size=1)
        self.conv2 = nn.Conv1d(D_FF, D_MODEL, kernel_size=1)
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.norm2 = nn.LayerNorm(D_MODEL)

    def forward(self, x):
        x = self.norm1(x + self.attention(x))
        y = self.conv2(F.gelu(self.conv1(x.transpose(-1, 1)))).transpose(-1, 1)
        return self.norm2(x + y)


class _Encoder(nn.Module):
    """One encoder layer, then a final LayerNorm (`Transformer_EncDec.py`, `Encoder`)."""

    def __init__(self):
        super().__init__()
        self.attn_layers = nn.ModuleList([_EncoderLayer()])
        self.norm = nn.LayerNorm(D_MODEL)

    def forward(self, x):
        for layer in self.attn_layers:
            x = layer(x)
        return self.norm(x)


class SANA(nn.Module):
    """(B, L, N) -> (B, L, N) correction, gated to nothing when `gating_init` is 0."""

    def __init__(self, n_var: int, window: int, gating_init: float = 0.0):
        super().__init__()
        self.gating = nn.Parameter(gating_init * torch.ones(n_var))
        self.temporal_embedding = nn.ModuleList([_TemporalEmbedding() for _ in range(n_var)])
        self.encoder = _Encoder()
        self.projection = nn.ModuleList([nn.Linear(D_MODEL, window) for _ in range(n_var)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)                                                   # (B, N, L)
        tokens = torch.stack([embed(x[:, i:i + 1, :])
                              for i, embed in enumerate(self.temporal_embedding)], dim=1)
        tokens = self.encoder(tokens)                                            # (B, N, D)
        out = torch.stack([proj(tokens[:, i, :])
                           for i, proj in enumerate(self.projection)], dim=1)   # (B, N, L)
        return out.permute(0, 2, 1) * torch.tanh(self.gating)
