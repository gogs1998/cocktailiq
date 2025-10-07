from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Dict, Iterable, List, Tuple

import networkx as nx
import numpy as np


def ingredients_from_recipe(recipe: Dict) -> List[str]:
    items = recipe.get("ingredients", [])
    return [i.get("ingredient", "").strip().lower() for i in items if i.get("ingredient")]


def build_cooccurrence_graph(recipes: Iterable[Dict], min_count: int = 1) -> nx.Graph:
    """Build an undirected co-occurrence graph over ingredients.

    Nodes: ingredient canonical names
    Edge weight: co-occurrence count across recipes
    """
    edge_counts: Counter[Tuple[str, str]] = Counter()
    nodes: Counter[str] = Counter()

    for r in recipes:
        ings = sorted(set(ingredients_from_recipe(r)))
        for ing in ings:
            if ing:
                nodes[ing] += 1
        for a, b in combinations(ings, 2):
            if a and b and a != b:
                key = (a, b) if a < b else (b, a)
                edge_counts[key] += 1

    # Build initial graph with raw counts
    G = nx.Graph()
    for n, c in nodes.items():
        if c >= 1:
            G.add_node(n, count=c)
    for (a, b), w in edge_counts.items():
        if w >= min_count:
            G.add_edge(a, b, weight=float(w))

    # Convert raw counts to PMI weights
    total_pairs = float(sum(edge_counts.values())) + 1e-8
    node_totals = {n: float(G.nodes[n]['count']) for n in G.nodes}
    for u, v, d in list(G.edges(data=True)):
        co = d.get('weight', 1.0)
        p_uv = co / total_pairs
        p_u = node_totals[u] / max(1.0, sum(node_totals.values()))
        p_v = node_totals[v] / max(1.0, sum(node_totals.values()))
        with np.errstate(divide='ignore'):
            pmi = np.log((p_uv + 1e-8) / (p_u * p_v + 1e-12))
        sppmi = float(max(pmi, 0.0))
        G[u][v]['weight'] = sppmi if sppmi > 0.0 else 1e-6
    return G


def to_edgelist(G: nx.Graph) -> List[Tuple[str, str, float]]:
    return [(u, v, float(d.get("weight", 1.0))) for u, v, d in G.edges(data=True)]



