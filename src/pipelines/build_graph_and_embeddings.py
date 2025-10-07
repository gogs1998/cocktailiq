from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import networkx as nx
import numpy as np

from src.data.build_graph import build_cooccurrence_graph
from src.models.embeddings.node2vec import node2vec_baseline


def build_from_recipes(recipes: Iterable[Dict], dim: int = 128):
    G = build_cooccurrence_graph(recipes)
    vectors = node2vec_baseline(G, dim=dim)
    return G, vectors


def save_vectors(name_to_vec: Dict[str, np.ndarray], path: Path) -> None:
    serializable = {k: v.tolist() for k, v in name_to_vec.items()}
    path.write_text(json.dumps(serializable))


def load_vectors(path: Path) -> Dict[str, np.ndarray]:
    data = json.loads(Path(path).read_text())
    return {k: np.array(v, dtype=float) for k, v in data.items()}



