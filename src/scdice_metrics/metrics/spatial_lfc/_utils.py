from __future__ import annotations

import numpy as np


def to_dense(x) -> np.ndarray:
    if hasattr(x, "todense"):
        return np.asarray(x.todense())
    return np.asarray(x)
