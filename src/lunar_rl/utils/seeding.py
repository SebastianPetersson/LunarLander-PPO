"""Training RNG setup and the default evaluation seed."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

TEST_SEED_START = 10_000


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
