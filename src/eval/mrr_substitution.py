from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.recommend.substitute import top_k_substitutes


def load_vectors(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(path.read_text())
    return {k: np.array(v, dtype=float) for k, v in data.items()}


def load_benchmark(path: Path) -> List[Tuple[str, List[str]]]:
    data = json.loads(path.read_text())
    return [(q["ingredient"], q["expected"]) for q in data["queries"]]


def mrr_at_k(vectors: Dict[str, np.ndarray], queries: List[Tuple[str, List[str]]], k: int = 10) -> float:
    rr = []
    for target, expected in queries:
        res = top_k_substitutes(target, vectors, k=k)
        rank = None
        for i, (name, _) in enumerate(res, start=1):
            if name in expected:
                rank = i
                break
        rr.append(1.0 / rank if rank is not None else 0.0)
    return float(np.mean(rr) if rr else 0.0)


def main():
    vecs = load_vectors(Path("data/processed/ingredient_vectors.json"))
    bench = load_benchmark(Path("eval/benchmarks/substitution_example.json"))
    mrr = mrr_at_k(vecs, bench, k=10)
    print(json.dumps({"MRR@10": mrr}))


if __name__ == "__main__":
    main()


