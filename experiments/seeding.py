"""Global RNG seeding, called once at the start of each experiment."""
from __future__ import annotations

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed numpy and torch (CPU and CUDA). Weight initialisation and batch shuffling both
    draw from torch's global generator, so this one call makes the configured seed decide
    both (M2N2 seeds globally the same way, `reference/M2N2/utils/tools.py:30`)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # A known source of GPU nondeterminism, kept as it was so GPU numbers do not move.
        torch.backends.cudnn.benchmark = True
