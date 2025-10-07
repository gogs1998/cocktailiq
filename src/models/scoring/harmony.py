from __future__ import annotations

from itertools import combinations
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

from .compatibility import compatibility


def harmony_score(
    vectors: Iterable[np.ndarray],
    compat_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    redundancy_penalty: float = 0.0,
) -> float:
    """Mean pairwise compatibility minus redundancy penalty.

    compat_fn: if None, uses cosine-only compatibility.
    redundancy_penalty: subtracts k * redundancy_penalty for k pairs with cos>0.9
    """
    vecs: List[np.ndarray] = [v for v in vectors if v is not None]
    if len(vecs) < 2:
        return 0.0
    scores: List[float] = []
    redundant = 0
    for a, b in combinations(vecs, 2):
        if compat_fn:
            s = compat_fn(a, b)
        else:
            s = compatibility(a, b)
        scores.append(s)
        # redundancy heuristic
        na = np.linalg.norm(a); nb = np.linalg.norm(b)
        if na > 0 and nb > 0 and float(np.dot(a, b) / (na * nb)) > 0.9:
            redundant += 1
    return float((np.mean(scores) if scores else 0.0) - redundancy_penalty * redundant)



