from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import json

import numpy as np

from src.recommend.substitute import top_k_substitutes
from src.models.scoring.chemistry import jaccard_overlap


def load_claude_substitution_scores(path: str) -> Dict[str, List[Tuple[str, float]]]:
    """Load Claude's precomputed substitution scores if available.

    Returns a mapping: target_ingredient -> list of (candidate, score) sorted desc.
    All keys are lowercased for consistent lookups.
    """
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        raw = data.get("substitution_scores") or {}
        out: Dict[str, List[Tuple[str, float]]] = {}
        for k, lst in raw.items():
            k_l = (k or "").strip().lower()
            # Items may be [name, score] pairs; normalize and coerce to floats
            pairs: List[Tuple[str, float]] = []
            for item in lst:
                if not item:
                    continue
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    name = (item[0] or "").strip().lower()
                    try:
                        score = float(item[1])
                    except Exception:
                        # If score is not numeric, skip
                        continue
                    pairs.append((name, score))
                elif isinstance(item, dict) and "name" in item and "score" in item:
                    name = (str(item.get("name")) or "").strip().lower()
                    try:
                        score = float(item.get("score"))
                    except Exception:
                        continue
                    pairs.append((name, score))
            # Ensure sorted descending by score
            pairs.sort(key=lambda x: x[1], reverse=True)
            out[k_l] = pairs
        return out
    except Exception:
        return {}


def top_k_substitutes_ensemble(
    target: str,
    vectors: Dict[str, np.ndarray],
    k: int = 10,
    name_to_compounds: Optional[Dict[str, List[str]]] = None,
    name_to_category: Optional[Dict[str, str]] = None,
    alpha: float = 1.0,
    beta: float = 0.2,
    claude_scores: Optional[Dict[str, List[Tuple[str, float]]]] = None,
    use_blend: bool = False,
    w_claude: float = 0.8,
    candidate_pool_k: int = 100,
    category_boost: float = 0.0,
    use_mmr: bool = False,
    lambda_diversity: float = 0.15,
    exclude_names: Optional[Set[str]] = None,
) -> List[Tuple[str, float]]:
    """Return top-k substitutes using Claude scores when available.

    If claude_scores has the target, prefer those candidates. Optionally blend
    with our similarity-based scores when use_blend=True. Otherwise, fall back
    to our similarity method.
    """
    t = (target or "").strip().lower()
    if claude_scores and t in claude_scores:
        claude_top = claude_scores[t]
        if not use_blend:
            return claude_top[:k]
        # Gather a broader candidate pool: union of Claude's and our top list
        our_top = top_k_substitutes(
            t,
            vectors,
            k=max(k, len(claude_top), candidate_pool_k),
            name_to_compounds=name_to_compounds,
            alpha=alpha,
            beta=beta,
        )
        base = dict(our_top)
        candidates = {name for name, _ in claude_top}
        candidates.update({name for name, _ in our_top})
        if exclude_names:
            candidates = {n for n in candidates if n not in exclude_names}

        # Normalize our base scores to [0,1]
        if base:
            b_vals = list(base.values())
            b_min, b_max = min(b_vals), max(b_vals)
            b_denom = (b_max - b_min) if (b_max > b_min) else 1.0
        else:
            b_min, b_denom = 0.0, 1.0

        # Normalize Claude scores to [0,1]
        c_map = {name: float(s) for name, s in claude_top}
        if c_map:
            c_vals = list(c_map.values())
            c_min, c_max = min(c_vals), max(c_vals)
            c_denom = (c_max - c_min) if (c_max > c_min) else 1.0
        else:
            c_min, c_denom = 0.0, 1.0

        combined: List[Tuple[str, float]] = []
        target_cat = (name_to_category.get(t) if name_to_category else None)
        for name in candidates:
            c_raw = c_map.get(name, c_min)
            b_raw = base.get(name, b_min)
            c_norm = (c_raw - c_min) / c_denom
            b_norm = (b_raw - b_min) / b_denom
            final = w_claude * c_norm + (1.0 - w_claude) * b_norm
            if category_boost and target_cat is not None and name_to_category:
                cand_cat = name_to_category.get(name)
                if cand_cat is not None and cand_cat == target_cat:
                    final += float(category_boost)
            combined.append((name, final))
        # Optional MMR diversity re-ranking
        combined.sort(key=lambda x: x[1], reverse=True)
        if use_mmr and k > 1:
            combined = _mmr_rerank(combined, vectors, k, lambda_diversity)
            return combined
        return combined[:k]

    # No Claude scores available; fall back to our method
    sims = top_k_substitutes(
        t,
        vectors,
        k=max(k, candidate_pool_k),
        name_to_compounds=name_to_compounds,
        alpha=alpha,
        beta=beta,
    )
    if exclude_names:
        sims = [(n, s) for (n, s) in sims if n not in exclude_names]
    if not category_boost or not name_to_category:
        return sims[:k]
    target_cat = name_to_category.get(t)
    boosted: List[Tuple[str, float]] = []
    for name, s in sims:
        add = category_boost if target_cat is not None and name_to_category.get(name) == target_cat else 0.0
        boosted.append((name, float(s) + float(add)))
    boosted.sort(key=lambda x: x[1], reverse=True)
    if use_mmr and k > 1:
        return _mmr_rerank(boosted, vectors, k, lambda_diversity)
    return boosted[:k]


def _mmr_rerank(
    candidates: List[Tuple[str, float]],
    vectors: Dict[str, np.ndarray],
    k: int,
    lambda_diversity: float,
) -> List[Tuple[str, float]]:
    """Maximal Marginal Relevance re-ranking to encourage diversity.

    candidates: list of (name, score) sorted by score desc
    lambda_diversity: weight in [0,1]; higher favors relevance, lower favors diversity
    """
    if not candidates:
        return []
    names, scores = zip(*candidates)
    scores = np.array(scores, dtype=float)
    s_min, s_max = float(scores.min()), float(scores.max())
    denom = (s_max - s_min) if s_max > s_min else 1.0
    scores_norm = (scores - s_min) / denom

    # Precompute vectors where available
    vecs: Dict[str, np.ndarray] = {}
    for n in names:
        v = vectors.get(n)
        if v is not None:
            vecs[n] = v

    selected: List[str] = []
    selected_scores: List[float] = []
    # Greedy selection
    while len(selected) < min(k, len(candidates)):
        best_name = None
        best_score = -1.0
        for idx, n in enumerate(names):
            if n in selected:
                continue
            rel = float(scores_norm[idx])
            if not selected:
                mmr = rel
            else:
                # similarity to the most similar already selected item
                sim_max = 0.0
                v_n = vecs.get(n)
                if v_n is not None:
                    for s in selected:
                        v_s = vecs.get(s)
                        if v_s is None:
                            continue
                        # cosine similarity
                        na = float(np.linalg.norm(v_n)); nb = float(np.linalg.norm(v_s))
                        if na > 0.0 and nb > 0.0:
                            sim = float(np.dot(v_n, v_s) / (na * nb))
                            if sim > sim_max:
                                sim_max = sim
                # MMR combines relevance and novelty (1 - similarity)
                mmr = lambda_diversity * rel + (1.0 - lambda_diversity) * (1.0 - sim_max)
            if mmr > best_score:
                best_score = mmr
                best_name = n
        if best_name is None:
            break
        selected.append(best_name)
        # preserve original score value in output (use from candidates map)
        for nm, sc in candidates:
            if nm == best_name:
                selected_scores.append(float(sc))
                break

    return list(zip(selected, selected_scores))



def top_k_substitutes_ensemble_with_meta(
    target: str,
    vectors: Dict[str, np.ndarray],
    k: int = 10,
    name_to_compounds: Optional[Dict[str, List[str]]] = None,
    name_to_category: Optional[Dict[str, str]] = None,
    alpha: float = 1.0,
    beta: float = 0.2,
    claude_scores: Optional[Dict[str, List[Tuple[str, float]]]] = None,
    use_blend: bool = True,
    w_claude: float = 0.8,
    candidate_pool_k: int = 100,
    category_boost: float = 0.0,
    use_mmr: bool = True,
    lambda_diversity: float = 0.15,
    exclude_names: Optional[Set[str]] = None,
) -> List[Dict[str, float]]:
    """Return top-k substitutes with explanation metadata per candidate.

    Fields per item: ingredient, score, claude_norm, cosine, chem_overlap,
    category_match (0/1), mmr_delta (rank shift after MMR), final (same as score).
    """
    t = (target or "").strip().lower()
    # Helper: cosine similarity
    def _cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return 0.0
        na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    # First compute using ensemble logic to get combined list and the pieces
    if claude_scores and t in claude_scores:
        claude_top = claude_scores[t]
        if not use_blend:
            # Normalize claude to top-k with meta available only for claude score
            c_vals = [float(s) for _, s in claude_top]
            c_min, c_max = (min(c_vals), max(c_vals)) if c_vals else (0.0, 1.0)
            c_denom = (c_max - c_min) if (c_max > c_min) else 1.0
            out = []
            for name, c_raw in claude_top[:k]:
                cosv = _cos(vectors.get(t), vectors.get(name))
                chem = 0.0
                if name_to_compounds is not None:
                    chem = jaccard_overlap(name_to_compounds.get(t, []), name_to_compounds.get(name, []))
                out.append({
                    "ingredient": name,
                    "score": float(c_raw),
                    "claude_norm": (float(c_raw) - c_min) / c_denom,
                    "cosine": cosv,
                    "chem_overlap": float(chem),
                    "category_match": 1.0 if (name_to_category and name_to_category.get(name) == name_to_category.get(t)) else 0.0,
                    "mmr_delta": 0.0,
                    "final": float(c_raw),
                })
            return out

        # Blend case
        our_top = top_k_substitutes(
            t,
            vectors,
            k=max(k, len(claude_top), candidate_pool_k),
            name_to_compounds=name_to_compounds,
            alpha=alpha,
            beta=beta,
        )
        base = dict(our_top)
        candidates = {name for name, _ in claude_top}
        candidates.update({name for name, _ in our_top})
        if exclude_names:
            candidates = {n for n in candidates if n not in exclude_names}

        # Normalize our base scores to [0,1]
        if base:
            b_vals = list(base.values())
            b_min, b_max = min(b_vals), max(b_vals)
            b_denom = (b_max - b_min) if (b_max > b_min) else 1.0
        else:
            b_min, b_denom = 0.0, 1.0

        # Normalize Claude scores to [0,1]
        c_map = {name: float(s) for name, s in claude_top}
        if c_map:
            c_vals = list(c_map.values())
            c_min, c_max = min(c_vals), max(c_vals)
            c_denom = (c_max - c_min) if (c_max > c_min) else 1.0
        else:
            c_min, c_denom = 0.0, 1.0

        combined: List[Tuple[str, float]] = []
        meta_map: Dict[str, Dict[str, float]] = {}
        target_cat = (name_to_category.get(t) if name_to_category else None)
        for name in candidates:
            c_raw = c_map.get(name, c_min)
            b_raw = base.get(name, b_min)
            c_norm = (c_raw - c_min) / c_denom
            b_norm = (b_raw - b_min) / b_denom
            final = w_claude * c_norm + (1.0 - w_claude) * b_norm
            # Category match is independent of any boost
            cat_match = 1.0 if (name_to_category and target_cat is not None and name_to_category.get(name) == target_cat) else 0.0
            if category_boost and cat_match:
                final += float(category_boost)
            combined.append((name, final))
            # compute cosine and chem
            cosv = _cos(vectors.get(t), vectors.get(name))
            chem = 0.0
            if name_to_compounds is not None:
                chem = jaccard_overlap(name_to_compounds.get(t, []), name_to_compounds.get(name, []))
            meta_map[name] = {
                "claude_norm": float(c_norm),
                "cosine": float(cosv),
                "chem_overlap": float(chem),
                "category_match": float(cat_match),
            }

        # Save original ranks before MMR
        combined.sort(key=lambda x: x[1], reverse=True)
        original_order = {n: i for i, (n, _) in enumerate(combined)}
        reranked = combined
        if use_mmr and k > 1:
            reranked = _mmr_rerank(combined, vectors, k, lambda_diversity)
        # Build output with mmr deltas
        out: List[Dict[str, float]] = []
        for i, (name, score) in enumerate(reranked[:k]):
            mmr_delta = float(original_order.get(name, i) - i)
            m = meta_map.get(name, {})
            out.append({
                "ingredient": name,
                "score": float(score),
                "claude_norm": m.get("claude_norm", 0.0),
                "cosine": m.get("cosine", 0.0),
                "chem_overlap": m.get("chem_overlap", 0.0),
                "category_match": m.get("category_match", 0.0),
                "mmr_delta": mmr_delta,
                "final": float(score),
            })
        return out

    # No Claude fallback
    sims = top_k_substitutes(
        t,
        vectors,
        k=max(k, candidate_pool_k),
        name_to_compounds=name_to_compounds,
        alpha=alpha,
        beta=beta,
    )
    if exclude_names:
        sims = [(n, s) for (n, s) in sims if n not in exclude_names]
    target_cat = name_to_category.get(t) if name_to_category else None
    boosted: List[Tuple[str, float]] = []
    meta_map: Dict[str, Dict[str, float]] = {}
    for name, s in sims:
        # Category match independent of boost; boost only affects final
        cat_match = 1.0 if (name_to_category and target_cat is not None and name_to_category.get(name) == target_cat) else 0.0
        final = float(s) + (float(category_boost) if (category_boost and cat_match) else 0.0)
        boosted.append((name, final))
        cosv = _cos(vectors.get(t), vectors.get(name))
        chem = 0.0
        if name_to_compounds is not None:
            chem = jaccard_overlap(name_to_compounds.get(t, []), name_to_compounds.get(name, []))
        meta_map[name] = {
            "claude_norm": 0.0,
            "cosine": float(cosv),
            "chem_overlap": float(chem),
            "category_match": float(cat_match),
        }
    boosted.sort(key=lambda x: x[1], reverse=True)
    original_order = {n: i for i, (n, _) in enumerate(boosted)}
    if use_mmr and k > 1:
        boosted = _mmr_rerank(boosted, vectors, k, lambda_diversity)
    out: List[Dict[str, float]] = []
    for i, (name, score) in enumerate(boosted[:k]):
        mmr_delta = float(original_order.get(name, i) - i)
        m = meta_map.get(name, {})
        out.append({
            "ingredient": name,
            "score": float(score),
            "claude_norm": m.get("claude_norm", 0.0),
            "cosine": m.get("cosine", 0.0),
            "chem_overlap": m.get("chem_overlap", 0.0),
            "category_match": m.get("category_match", 0.0),
            "mmr_delta": mmr_delta,
            "final": float(score),
        })
    return out

