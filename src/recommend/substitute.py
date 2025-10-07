import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from src.models.scoring.chemistry import jaccard_overlap

def cosine(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na*nb))

def top_k_substitutes(
    target: str,
    vectors: Dict[str, np.ndarray],
    k: int = 10,
    name_to_compounds: Optional[Dict[str, List[str]]] = None,
    alpha: float = 1.0,
    beta: float = 0.2,
) -> List[Tuple[str, float]]:
    if target not in vectors:
        return []
    t = vectors[target]
    sims = []
    for name, v in vectors.items():
        if name == target:
            continue
        s = cosine(t, v)
        if name_to_compounds is not None:
            s += beta * jaccard_overlap(name_to_compounds.get(target, []), name_to_compounds.get(name, []))
        sims.append((name, s))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:k]
