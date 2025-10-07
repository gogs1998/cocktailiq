from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Tuple, Union
from pathlib import Path
import json

import numpy as np

from src.recommend.substitute import top_k_substitutes
from src.recommend.similar import top_k_similar_vectors
from src.models.mixture.cocktail_vector import compute_cocktail_vector
from src.models.balance.gmm_balance import BalanceModel
from src.models.scoring.harmony import harmony_score
from src.models.scoring.chemistry import jaccard_overlap
from src.recommend.ensemble import (
    load_claude_substitution_scores,
    top_k_substitutes_ensemble,
    top_k_substitutes_ensemble_with_meta,
)
from src.utils.aliases import canonical

app = FastAPI(title="CocktailIQ API")

class SubstituteReq(BaseModel):
    ingredient: str
    top_k: int = 5

@app.get("/health")
def health():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def root():
    return (
        """
        <html>
          <head><title>CocktailIQ API</title></head>
          <body style="font-family:system-ui,Segoe UI,Arial,sans-serif;padding:24px">
            <h2>🍸 CocktailIQ API</h2>
            <p>Endpoints:</p>
            <ul>
              <li><code>/health</code></li>
              <li><code>/substitute</code> (POST)</li>
              <li><code>/similar</code> (POST)</li>
              <li><code>/balance</code> (POST)</li>
              <li><code>/generate</code> (POST)</li>
              <li><code>/chem_overlap</code> (POST)</li>
            </ul>
          </body>
        </html>
        """
    )


# In-memory simple stores (to be replaced by proper loaders)
VECTORS: Dict[str, np.ndarray] = {}
COCKTAILS: Dict[str, Dict] = {}
BALANCE = BalanceModel()
COMPOUNDS: Dict[str, List[str]] = {}
CLAUDE_SCORES: Dict[str, List[Tuple[str, float]]] = {}
ENSEMBLE_PARAMS = {"w_claude": 0.75, "candidate_pool_k": 100, "category_boost": 0.0, "lambda_diversity": 0.15}
CATEGORIES: Dict[str, str] = {}


def _try_load_vectors(path: str = "data/processed/ingredient_vectors.json"):
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            return {k: np.array(v, dtype=float) for k, v in data.items()}
        except Exception:
            return {}
    return {}


def _try_load_compounds(path: str = "data/processed/flavordb_join.json"):
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            return {k.strip().lower(): v.get("compounds", []) for k, v in data.items()}
        except Exception:
            return {}
    return {}
# Optional categories mapping
def _try_load_categories(path: str = "claude_work/data/processed/ingredient_categories.json"):
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            # Expect mapping: name -> category string
            return {k.strip().lower(): str(v) for k, v in data.items()}
        except Exception:
            return {}
    return {}


def _try_load_exclude_rules(path: str = "data/config/exclude_rules.json"):
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            return data
        except Exception:
            return {}
    return {}


# Eagerly load if available
VECTORS.update(_try_load_vectors())
COMPOUNDS.update(_try_load_compounds())
CATEGORIES.update(_try_load_categories())
EXCLUDE_RULES = _try_load_exclude_rules()
try:
    CLAUDE_SCORES.update(
        load_claude_substitution_scores(
            "claude_work/data/processed/substitution_model.json"
        )
    )
    # Optional tuned params
    _p = Path("data/processed/ensemble_tuned.json")
    if _p.exists():
        try:
            _cfg = json.loads(_p.read_text())
            best = _cfg.get("best") or {}
            wc = float(best.get("w_claude", ENSEMBLE_PARAMS["w_claude"]))
            pool = int(best.get("candidate_pool_k", ENSEMBLE_PARAMS["candidate_pool_k"]))
            catb = float(best.get("category_boost", ENSEMBLE_PARAMS.get("category_boost", 0.0)))
            lam = float(best.get("lambda_diversity", ENSEMBLE_PARAMS.get("lambda_diversity", 0.15)))
            ENSEMBLE_PARAMS.update({"w_claude": wc, "candidate_pool_k": pool, "category_boost": catb, "lambda_diversity": lam})
        except Exception:
            pass
except Exception:
    pass


def _try_load_cocktails(path: str = "claude_work/data/gold/cocktails_curated.json"):
    p = Path(path)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            by_name = {}
            for r in data:
                name = (r.get("name") or "").strip()
                if name:
                    by_name[name] = r
            return by_name
        except Exception:
            return {}
    return {}


COCKTAILS.update(_try_load_cocktails())


def _fit_balance_from_cocktails():
    # Fit GMM centroids using available cocktails and vectors (if enough data)
    try:
        vecs = []
        for r in COCKTAILS.values():
            v = compute_cocktail_vector(r, VECTORS, technique_modules=None)
            if v is not None:
                vecs.append(v)
        if len(vecs) >= 20:
            import numpy as _np
            X = _np.stack(vecs)
            BALANCE.fit(X)
    except Exception:
        pass


_fit_balance_from_cocktails()


class SubstituteItem(BaseModel):
    ingredient: str
    score: float
    claude_norm: float | None = None
    cosine: float | None = None
    chem_overlap: float | None = None
    category_match: float | None = None
    mmr_delta: float | None = None
    final: float | None = None


class SubstituteResp(BaseModel):
    results: List[SubstituteItem]


@app.post("/substitute", response_model=SubstituteResp)
def substitute(req: SubstituteReq):
    name = canonical(req.ingredient or "")
    
    # Build exclude list from rules
    exclude_names = set(EXCLUDE_RULES.get("global_excludes", []))
    
    # Add category-specific excludes
    target_category = CATEGORIES.get(name)
    if target_category and "category_excludes" in EXCLUDE_RULES:
        category_excludes = EXCLUDE_RULES["category_excludes"].get(target_category, [])
        exclude_names.update(category_excludes)
    
    sims_meta = top_k_substitutes_ensemble_with_meta(
        name,
        VECTORS,
        k=req.top_k,
        name_to_compounds=COMPOUNDS,
        name_to_category=CATEGORIES or None,
        claude_scores=CLAUDE_SCORES,
        use_blend=True,
        w_claude=float(ENSEMBLE_PARAMS.get("w_claude", 0.75)),
        candidate_pool_k=int(ENSEMBLE_PARAMS.get("candidate_pool_k", 100)),
        category_boost=float(ENSEMBLE_PARAMS.get("category_boost", 0.0)),
        use_mmr=True,
        lambda_diversity=float(ENSEMBLE_PARAMS.get("lambda_diversity", 0.15)),
        exclude_names=exclude_names,
    )
    
    # Apply additional filtering based on rules
    filtered_results = []
    similarity_threshold = EXCLUDE_RULES.get("similarity_threshold", 0.1)
    min_chem_overlap = EXCLUDE_RULES.get("min_chem_overlap", 0.05)
    
    for result in sims_meta:
        # Filter out very low similarity or chemistry overlap
        if (result.get("cosine", 0) >= similarity_threshold or 
            result.get("chem_overlap", 0) >= min_chem_overlap or
            result.get("claude_norm", 0) > 0.5):
            filtered_results.append(result)
    
    return {"results": filtered_results}


# (Removed simple /harmony to avoid duplicate route; advanced analyzer is defined below)


class SimilarReq(BaseModel):
    name: Optional[str] = None
    ingredients: Optional[List[Dict[str, float]]] = None  # [{ingredient, ml}]
    top_k: int = 5


@app.post("/similar")
def similar(req: SimilarReq):
    if req.name and req.name in COCKTAILS:
        recipe = COCKTAILS[req.name]
    else:
        recipe = {"technique": "shake", "ingredients": req.ingredients or []}
    v = compute_cocktail_vector(recipe, VECTORS, technique_modules=None)
    # Guard: if vector could not be computed, return empty results gracefully
    if v is None:
        return {"results": []}
    sims = top_k_similar_vectors(v, {n: compute_cocktail_vector(r, VECTORS) for n, r in COCKTAILS.items()}, k=req.top_k)
    return {"results": [{"cocktail": n, "score": float(s)} for n, s in sims]}


class BalanceReq(BaseModel):
    ingredients: List[Dict[str, float]]
    technique: str = "shake"


@app.post("/balance")
def balance(req: BalanceReq):
    recipe = {"technique": req.technique, "ingredients": req.ingredients}
    v = compute_cocktail_vector(recipe, VECTORS, technique_modules=None)
    # Balance score requires fitted GMM; fall back to 0.0 if not ready
    if getattr(BALANCE, "mu_", None) is not None:
        bal = BALANCE.balance_score(v)
    else:
        bal = 0.0
    # Harmony from pairwise ingredient vectors
    ingredient_vecs = []
    for it in req.ingredients:
        name = (it.get("ingredient") or "").strip().lower()
        if name in VECTORS:
            ingredient_vecs.append(VECTORS[name])
    harm = harmony_score(ingredient_vecs)
    return {"balance": float(bal), "harmony": float(harm)}


class GenerateReq(BaseModel):
    target: List[float]
    candidates: List[str]
    max_n: int = 4

from src.generate.optimizer import optimize_mix


@app.post("/generate")
def generate(req: GenerateReq):
    target = np.array(req.target, dtype=float)
    result = optimize_mix(target, req.candidates, VECTORS, max_n=req.max_n)
    return {"weights": result}


class ChemOverlapReq(BaseModel):
    a: str
    b: str


@app.post("/chem_overlap")
def chem_overlap(req: ChemOverlapReq):
    a = req.a.strip().lower(); b = req.b.strip().lower()
    score = jaccard_overlap(COMPOUNDS.get(a, []), COMPOUNDS.get(b, []))
    return {"overlap": float(score)}


# Load harmony meter
try:
    import sys
    sys.path.insert(0, "claude_work")
    from src.models.balance.harmony_meter import HarmonyMeter

    HARMONY_METER = HarmonyMeter(
        embeddings_path="claude_work/data/processed/gat_embeddings.json",
        flavordb_path="claude_work/data/processed/flavordb_join.json",
        categories_path="claude_work/data/processed/ingredient_categories.json"
    )
except Exception as e:
    print(f"Could not load harmony meter: {e}")
    HARMONY_METER = None


class HarmonyReq(BaseModel):
    ingredients: List[Dict[str, Union[str, float]]]  # [{"ingredient": str, "ml": float}]
    technique: str = "shake"


@app.post("/harmony")
def analyze_harmony(req: HarmonyReq):
    """Analyze cocktail balance and harmony."""
    if HARMONY_METER is None:
        return {"error": "Harmony meter not available"}

    recipe = {
        "ingredients": req.ingredients,
        "technique": req.technique
    }

    analysis = HARMONY_METER.analyze_cocktail(recipe)
    return analysis
