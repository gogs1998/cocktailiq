from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def cosine(a, b):
    if a is None or b is None:
        return 0.0
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def top_k_similar_vectors(
    target_vec: np.ndarray,
    name_to_vec: Dict[str, np.ndarray],
    k: int = 10,
) -> List[Tuple[str, float]]:
    sims = [(name, cosine(target_vec, v)) for name, v in name_to_vec.items()]
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:k]



