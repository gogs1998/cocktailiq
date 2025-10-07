from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import networkx as nx
import numpy as np
import torch

from src.data.build_graph import build_cooccurrence_graph
from src.models.embeddings.node2vec import node2vec_embeddings
from src.models.embeddings.gat_encoder import IngredientEncoder


def load_recipes(path: Path) -> list:
    return json.loads(path.read_text())


def load_compounds(path: Path) -> Dict[str, list]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {k.strip().lower(): v.get("compounds", []) for k, v in data.items()}


def build_chem_prior(names: list[str], name_to_compounds: Dict[str, list]) -> torch.Tensor:
    # Simple Jaccard overlap matrix
    def norm(s):
        return set([str(x).strip().lower() for x in s if x])
    N = len(names)
    M = torch.zeros((N, N), dtype=torch.float32)
    for i, a in enumerate(names):
        ca = norm(name_to_compounds.get(a, []))
        for j, b in enumerate(names):
            cb = norm(name_to_compounds.get(b, []))
            if not ca or not cb:
                M[i, j] = 0.0
            else:
                inter = len(ca & cb); union = len(ca | cb)
                M[i, j] = float(inter / union) if union else 0.0
    return M


def train_with_prior(
    vectors_init: Dict[str, np.ndarray],
    name_to_compounds: Dict[str, list],
    out_json: Path,
    steps: int = 500,
    lr: float = 1e-2,
    lambda_chem: float = 0.1,
):
    names = sorted(vectors_init.keys())
    X0 = np.stack([vectors_init[n] for n in names]).astype(np.float32)
    X = torch.tensor(X0, requires_grad=True)
    model = IngredientEncoder(d_latent=X0.shape[1])
    opt = torch.optim.Adam(list(model.parameters()) + [X], lr=lr)
    chem_prior = build_chem_prior(names, name_to_compounds)

    for _ in range(steps):
        opt.zero_grad()
        z, h, loss_prior = model(X, chem_prior=chem_prior, lambda_chem=lambda_chem)
        # self-reconstruction to keep close to init
        loss_rec = torch.mean((z - X) ** 2)
        loss = loss_rec + (lambda_chem * (loss_prior if loss_prior is not None else 0.0))
        loss.backward()
        opt.step()

    name_to_vec = {n: z[i].detach().cpu().numpy().tolist() for i, n in enumerate(names)}
    out_json.write_text(json.dumps(name_to_vec))


def main():
    recipes = load_recipes(Path("data/gold/cocktails.json"))
    G = build_cooccurrence_graph(recipes)
    base = node2vec_embeddings(G, dim=128)
    compounds = load_compounds(Path("data/processed/flavordb_join.json"))
    out = Path("data/processed/ingredient_vectors.json")
    train_with_prior(base, compounds, out)
    print(f"Wrote vectors with chemistry prior -> {out}")


if __name__ == "__main__":
    main()


