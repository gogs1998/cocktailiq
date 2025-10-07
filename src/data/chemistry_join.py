from typing import Dict, List, Set


def _normalize_compounds(names: List[str]) -> Set[str]:
    return {str(n).strip().lower() for n in names if n}


def join_chemistry(ingredients: List[str], flavordb: Dict[str, dict]) -> Dict[str, dict]:
    """Join simple FlavorDB-like mapping onto ingredient list with confidence.

    Expects flavordb[name] = {"compounds": [..]}
    Confidence: 1.0 if direct hit, else 0.0. Compounds stored normalized.
    """
    out: Dict[str, dict] = {}
    for ing in ingredients:
        key = ing.lower()
        if key in flavordb:
            comps = _normalize_compounds(flavordb[key].get("compounds", []))
            out[ing] = {"compounds": sorted(comps), "confidence": 1.0}
        else:
            out[ing] = {"compounds": [], "confidence": 0.0}
    return out


def compound_overlap_score(a_compounds: List[str], b_compounds: List[str]) -> float:
    a = _normalize_compounds(a_compounds)
    b = _normalize_compounds(b_compounds)
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter / union) if union > 0 else 0.0
