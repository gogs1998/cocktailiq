from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict

import networkx as nx
import numpy as np

from src.data.build_graph import build_cooccurrence_graph
from src.models.embeddings.node2vec import node2vec_embeddings
from src.pipelines.train_embeddings import load_recipes, load_compounds, train_with_prior
from src.eval.mrr_substitution import load_benchmark, mrr_at_k


def main():
    recipes = load_recipes(Path("data/gold/cocktails.json"))
    G = build_cooccurrence_graph(recipes)
    bench = load_benchmark(Path("eval/benchmarks/substitution_example.json"))
    compounds = load_compounds(Path("data/processed/flavordb_join.json"))

    best = {"mrr": -1.0}
    grid = {
        "dim": [128],
        "num_walks": [8, 12],
        "walk_len": [30, 40],
        "window": [8, 10],
        "lambda_chem": [0.05, 0.1, 0.2],
    }
    for dim, num_walks, walk_len, window, lambda_chem in itertools.product(
        grid["dim"], grid["num_walks"], grid["walk_len"], grid["window"], grid["lambda_chem"]
    ):
        base = node2vec_embeddings(G, dim=dim, num_walks=num_walks, walk_len=walk_len, window=window)
        tmp = Path("data/processed/_tmp_vectors.json")
        train_with_prior(base, compounds, tmp, steps=200, lr=1e-2, lambda_chem=lambda_chem)
        # evaluate
        vecs = {k: np.array(v, dtype=float) for k, v in json.loads(tmp.read_text()).items()}
        mrr = mrr_at_k(vecs, bench, k=10)
        if mrr > best["mrr"]:
            best = {
                "mrr": mrr,
                "dim": dim,
                "num_walks": num_walks,
                "walk_len": walk_len,
                "window": window,
                "lambda_chem": lambda_chem,
            }
            Path("data/processed/ingredient_vectors.json").write_text(json.dumps({k: v.tolist() for k, v in vecs.items()}))
    print(json.dumps({"best": best}))


if __name__ == "__main__":
    main()


