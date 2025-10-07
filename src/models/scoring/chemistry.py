from __future__ import annotations

from typing import Dict, Iterable, List, Set


def _normalize_compounds(names: Iterable[str]) -> Set[str]:
    return {str(n).strip().lower() for n in names if n}


def jaccard_overlap(a: Iterable[str], b: Iterable[str]) -> float:
    aa = _normalize_compounds(a)
    bb = _normalize_compounds(b)
    if not aa or not bb:
        return 0.0
    inter = len(aa & bb)
    union = len(aa | bb)
    return float(inter / union) if union > 0 else 0.0


def chem_overlap_by_names(
    name_to_compounds: Dict[str, List[str]],
    name_a: str,
    name_b: str,
) -> float:
    a = name_to_compounds.get(name_a.strip().lower(), [])
    b = name_to_compounds.get(name_b.strip().lower(), [])
    return jaccard_overlap(a, b)


