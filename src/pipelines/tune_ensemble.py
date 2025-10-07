import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

from src.recommend.ensemble import load_claude_substitution_scores, top_k_substitutes_ensemble


def load_vectors(path: str) -> Dict[str, np.ndarray]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: np.array(v, dtype=float) for k, v in data.items()}


def load_benchmark(path: str) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_mrr(predictions: List[str], expected: List[str]) -> float:
    for i, pred in enumerate(predictions):
        if pred in expected:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(predictions: List[str], expected: List[str], k: int) -> float:
    top = predictions[:k]
    hits = len(set(top) & set(expected))
    return hits / len(expected) if expected else 0.0


def evaluate_settings(
    substitution_scores: Dict[str, List[Tuple[str, float]]],
    vectors: Dict[str, np.ndarray],
    benchmark: Dict,
    w_claude: float,
    candidate_pool_k: int,
    categories: Optional[Dict[str, str]] = None,
    category_boost: float = 0.0,
    use_mmr: bool = True,
    lambda_diversity: float = 0.15,
) -> Dict:
    k = benchmark["scoring"]["k"]
    mrrs: List[float] = []
    r5s: List[float] = []
    for tc in benchmark["test_cases"]:
        ing = tc["ingredient"].strip().lower()
        expected = tc["expected_substitutes"]
        preds = top_k_substitutes_ensemble(
            ing,
            vectors,
            k=k,
            name_to_compounds=None,
            name_to_category=categories,
            claude_scores=substitution_scores,
            use_blend=True,
            w_claude=w_claude,
            candidate_pool_k=candidate_pool_k,
            category_boost=category_boost,
            use_mmr=use_mmr,
            lambda_diversity=lambda_diversity,
        )
        names = [n for n, _ in preds]
        mrrs.append(compute_mrr(names, expected))
        r5s.append(recall_at_k(names, expected, 5))
    return {
        "MRR@10": float(np.mean(mrrs)),
        "Recall@5": float(np.mean(r5s)),
        "w_claude": w_claude,
        "candidate_pool_k": candidate_pool_k,
        "category_boost": category_boost,
        "lambda_diversity": lambda_diversity,
    }


def main():
    model_path = "claude_work/data/processed/substitution_model.json"
    bench_path = "claude_work/eval/benchmarks/substitution_benchmark.json"
    vec_path = "data/processed/ingredient_vectors.json"
    cat_path = "claude_work/data/processed/ingredient_categories.json"

    substitution_scores = load_claude_substitution_scores(model_path)
    benchmark = load_benchmark(bench_path)
    vectors = load_vectors(vec_path) if Path(vec_path).exists() else {}
    categories = json.loads(Path(cat_path).read_text(encoding="utf-8")) if Path(cat_path).exists() else None

    grid_w = [0.6, 0.7, 0.75, 0.8, 0.9]
    grid_pool = [50, 100, 150]
    grid_cat_boost = [0.0, 0.05, 0.1, 0.15]
    grid_lambda = [0.10, 0.15, 0.20, 0.30]

    results: List[Dict] = []
    for w in grid_w:
        for pool in grid_pool:
            for cb in grid_cat_boost:
                for lam in grid_lambda:
                    res = evaluate_settings(
                        substitution_scores,
                        vectors,
                        benchmark,
                        w,
                        pool,
                        categories=categories,
                        category_boost=cb,
                        use_mmr=True,
                        lambda_diversity=lam,
                    )
                    print(
                        f"w={w:.2f} pool={pool} cat_boost={cb:.2f} lam={lam:.2f} -> MRR@10={res['MRR@10']:.4f} Recall@5={res['Recall@5']:.4f}"
                    )
                    results.append(res)

    # pick best by Recall@5 then MRR
    results.sort(key=lambda r: (r["Recall@5"], r["MRR@10"]), reverse=True)
    best = results[0] if results else {}
    out_path = Path("data/processed/ensemble_tuned.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"best": best, "all": results}, indent=2), encoding="utf-8")
    print(f"Saved best settings to {out_path}")


if __name__ == "__main__":
    main()


