"""Action interface shared by the feedforward and recurrent policies."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Agent(Protocol):
    def act(self, obs: np.ndarray, deterministic: bool = True) -> int:
        """Return a discrete action for a single (unbatched) observation.

        ``deterministic=True`` means "exploit": greedy / argmax action, no
        exploration noise. Evaluation always uses it.
        """
        ...
