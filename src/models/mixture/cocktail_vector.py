from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.models.technique.transforms import apply_transform


def compute_cocktail_vector(
    recipe: Dict,
    ingredient_vectors: Dict[str, np.ndarray],
    technique_modules: Optional[Dict[str, object]] = None,
) -> Optional[np.ndarray]:
    """Weighted mixture of transformed ingredient vectors.

    recipe: {
      'technique': 'shake'|'stir'|'blend'|'build',
      'ingredients': [{'ingredient': name, 'ml': float}, ...]
    }
    """
    items: List[Dict] = recipe.get("ingredients", [])
    if not items:
        return None
    weights: List[float] = []
    parts: List[np.ndarray] = []
    technique = (recipe.get("technique") or "unknown").lower()
    for it in items:
        name = (it.get("ingredient") or "").strip().lower()
        ml = float(it.get("ml", 0.0) or 0.0)
        if name not in ingredient_vectors:
            continue
        z = ingredient_vectors[name]
        if technique_modules:
            # apply per-cocktail technique transform uniformly to all parts
            z = apply_transform(z, technique, technique_modules)
        parts.append(z)
        weights.append(max(ml, 0.0))

    if not parts:
        return None
    W = np.array(weights, dtype=float)
    X = np.stack(parts)
    denom = W.sum() if W.sum() > 0 else len(W)
    v = (W.reshape(-1, 1) * X).sum(axis=0) / float(denom)
    return v



