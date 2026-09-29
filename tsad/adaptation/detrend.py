"""The trend estimate M2N2 subtracts before reconstruction and adds back after.

Port of `Detrender` in `reference/M2N2/models/Normalizer.py`. The estimate is a per-feature
exponential average of the batch mean, updated once per incoming batch and never by
gradient. It starts at zero, and it is only observed while streaming, so a model trained
with a detrender attached sees exactly what it would have seen without one — which is what
the reference does too, since `_update_statistics` is called only in `online()`
(`reference/M2N2/Exp/MLP.py:196`).

Why it matters: M2N2's Table 3 ablation reports adaptation without detrending collapsing
(MSL F1 0.019 against 0.440 with it). Adapting to a shifted level teaches the model the new
level rather than the new shape, and the reconstruction error stops meaning anything.
"""
import torch
import torch.nn as nn


class Detrender(nn.Module):
    """A per-feature level estimate, subtracted from inputs and added back to outputs."""

    def __init__(self, num_features: int, gamma: float = 0.99):
        super().__init__()
        self.num_features = num_features
        self.gamma = gamma
        self.mean = nn.Parameter(torch.zeros(1, 1, num_features), requires_grad=False)

    @torch.no_grad()
    def observe(self, x: torch.Tensor) -> None:
        """Fold one batch into the estimate: `mean <- gamma * mean + (1 - gamma) * mu`."""
        dims = tuple(range(0, x.ndim - 1))
        mu = torch.mean(x, dim=dims, keepdim=True).detach()
        self.mean.lerp_(mu, 1.0 - self.gamma)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.mean

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mean

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            return self.normalize(x)
        if mode == "denorm":
            return self.denormalize(x)
        raise ValueError(f"Unknown detrend mode: {mode!r}")

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, gamma={self.gamma}"
