from pathlib import Path
import json, re
from typing import Dict, List
from src.utils.aliases import canonical
from src.data.normalize import safe_normalize_measure

def load_thecocktaildb(json_path: Path) -> List[Dict]:
    data = json.loads(Path(json_path).read_text())
    out = []
    for drink in data.get("drinks", []):
        ings = []
        for i in range(1, 16):
            ing = drink.get(f"strIngredient{i}")
            mea = drink.get(f"strMeasure{i}")
            if ing:
                ings.append({
                    "ingredient": canonical(ing),
                    "measure": mea or "",
                    "ml": float(safe_normalize_measure(mea or "")),
                })
        out.append({
            "name": drink["strDrink"],
            "technique": infer_technique(drink.get("strInstructions","")),
            "ingredients": ings,
            "glass": drink.get("strGlass",""),
            "category": drink.get("strCategory",""),
            "alcoholic": drink.get("strAlcoholic",""),
        })
    return out

def infer_technique(text: str) -> str:
    t = text.lower()
    if "shake" in t: return "shake"
    if "stir" in t: return "stir"
    if "blend" in t: return "blend"
    if "build" in t: return "build"
    return "unknown"
