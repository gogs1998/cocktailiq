import numpy as np
from scipy.optimize import minimize

def optimize_mix(target_vec, ingredients, vectors, max_n=4, abv_limit=None, ingredient_abv=None):
    # Simple equal-weight start; SLSQP with sum-to-one and optional ABV constraint
    cand = [i for i in ingredients if i in vectors][:max_n]
    X = np.stack([vectors[i] for i in cand])
    n = X.shape[0]
    x0 = np.ones(n)/n

    def objective(w):
        combo = (w @ X)
        combo = combo / (np.linalg.norm(combo) + 1e-8)
        t = target_vec / (np.linalg.norm(target_vec) + 1e-8)
        return 1 - float(np.dot(combo, t))  # 1 - cosine

    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]
    if abv_limit is not None and ingredient_abv is not None:
        abvs = np.array([ingredient_abv.get(i, 0.0) for i in cand], dtype=float)
        cons.append({'type': 'ineq', 'fun': lambda w, a=abvs: abv_limit - float(np.dot(w, a))})

    bounds = [(0.0, 1.0)]*n
    res = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons)
    return {c: float(w) for c, w in zip(cand, res.x)}
