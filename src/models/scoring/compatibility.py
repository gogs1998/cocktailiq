from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compatibility(
    zi: np.ndarray,
    zj: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    chem_overlap_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    balance_gain_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
) -> float:
    cos = cosine(zi, zj)
    chem = chem_overlap_fn(zi, zj) if chem_overlap_fn else 0.0
    gain = balance_gain_fn(zi, zj) if balance_gain_fn else 0.0
    return float(alpha * cos + beta * chem + gamma * gain)



