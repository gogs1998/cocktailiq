from __future__ import annotations

from typing import Dict, List

import networkx as nx
import numpy as np
try:
    from gensim.models import Word2Vec  # type: ignore
    _HAS_GENSIM = True
except Exception:
    Word2Vec = None  # type: ignore
    _HAS_GENSIM = False
from sklearn.decomposition import TruncatedSVD


def _random_walk(G: nx.Graph, start: str, walk_len: int, rng: np.random.Generator) -> List[str]:
    walk = [start]
    current = start
    for _ in range(walk_len - 1):
        neigh = list(G.neighbors(current))
        if not neigh:
            break
        current = rng.choice(neigh)
        walk.append(current)
    return walk


def node2vec_walks(G: nx.Graph, num_walks: int = 10, walk_len: int = 40, seed: int = 42) -> List[List[str]]:
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    walks: List[List[str]] = []
    for _ in range(num_walks):
        rng.shuffle(nodes)
        for n in nodes:
            walks.append(_random_walk(G, n, walk_len, rng))
    return walks


def _svd_embeddings_from_walks(nodes: list[str], walks: List[List[str]], dim: int, window: int, seed: int) -> Dict[str, np.ndarray]:
    index = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    # Co-occurrence counts within window
    counts = np.zeros((N, N), dtype=np.float64)
    total = 0.0
    for w in walks:
        idxs = [index[n] for n in w if n in index]
        for i, ci in enumerate(idxs):
            left = max(0, i - window)
            right = min(len(idxs), i + window + 1)
            for j in range(left, right):
                if j == i:
                    continue
                cj = idxs[j]
                counts[ci, cj] += 1.0
                total += 1.0
    # PMI matrix with smoothing
    row_sum = counts.sum(axis=1, keepdims=True) + 1e-8
    col_sum = counts.sum(axis=0, keepdims=True) + 1e-8
    p_ij = counts / (total + 1e-8)
    p_i = row_sum / (total + 1e-8)
    p_j = col_sum / (total + 1e-8)
    with np.errstate(divide='ignore'):
        pmi = np.log((p_ij + 1e-8) / (p_i @ p_j + 1e-8))
    sppmi = np.maximum(pmi, 0.0)
    # Truncated SVD
    k = min(dim, max(10, min(N - 1, 128)))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    Z = svd.fit_transform(sppmi)
    # If k < dim, pad
    if Z.shape[1] < dim:
        pad = np.zeros((N, dim - Z.shape[1]), dtype=Z.dtype)
        Z = np.concatenate([Z, pad], axis=1)
    return {n: Z[i, :dim] for i, n in enumerate(nodes)}


def node2vec_embeddings(G: nx.Graph, dim: int = 128, num_walks: int = 10, walk_len: int = 40, window: int = 10, min_count: int = 1, workers: int = 1, seed: int = 42) -> Dict[str, np.ndarray]:
    nodes = list(G.nodes())
    walks = node2vec_walks(G, num_walks=num_walks, walk_len=walk_len, seed=seed)
    if _HAS_GENSIM and Word2Vec is not None:
        model = Word2Vec(sentences=walks, vector_size=dim, window=window, min_count=min_count, sg=1, workers=workers, seed=seed, epochs=10)
        return {n: (model.wv[n] if n in model.wv else np.random.default_rng(seed).normal(0, 1, size=(dim,))) for n in nodes}
    # Fallback: SVD on co-occurrence PMI
    return _svd_embeddings_from_walks(nodes, walks, dim=dim, window=window, seed=seed)



