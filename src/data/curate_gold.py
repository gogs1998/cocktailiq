"""Curate and enhance the gold cocktail dataset."""
import json
import re
from pathlib import Path
from typing import Dict, List, Any


# Conversion factors to ml
CONVERSIONS = {
    "oz": 30.0,
    "shot": 44.0,  # Standard US shot
    "ml": 1.0,
    "cl": 10.0,
    "l": 1000.0,
    "tsp": 5.0,
    "tbsp": 15.0,
    "dash": 0.6,  # ~1/8 tsp
    "drop": 0.05,
    "splash": 5.0,
    "part": 30.0,  # Assume parts are ~1 oz
}

# Garnish/non-measured ingredients
GARNISHES = {
    "ice", "nutmeg", "cinnamon", "mint", "lemon peel", "orange peel",
    "lime peel", "cherry", "cherries", "olive", "olives", "salt", "sugar",
    "whipped cream", "chocolate syrup", "caramel sauce", "mint leaf",
    "mint leaves", "basil", "rosemary", "thyme"
}


def parse_measure(measure_str: str) -> float:
    """Parse a measure string to ml."""
    if not measure_str or measure_str.strip() == "":
        return 0.0

    measure_str = measure_str.lower().strip()

    # Handle fractions
    fraction_match = re.search(r'(\d+)\s*/\s*(\d+)', measure_str)
    if fraction_match:
        numerator = float(fraction_match.group(1))
        denominator = float(fraction_match.group(2))
        fraction_value = numerator / denominator
    else:
        fraction_value = 0.0

    # Handle whole numbers
    whole_match = re.search(r'(\d+\.?\d*)\s*(?=\D|$)', measure_str)
    whole_value = float(whole_match.group(1)) if whole_match else 0.0

    # Total numeric value
    numeric = whole_value + fraction_value if whole_match and fraction_match else max(whole_value, fraction_value)

    # Find unit
    for unit, factor in CONVERSIONS.items():
        if unit in measure_str:
            return numeric * factor

    # Default to ml if no unit found but has numeric
    if numeric > 0:
        # If very small number, assume oz; if large, assume ml
        return numeric * 30.0 if numeric < 10 else numeric

    return 0.0


def infer_technique(instructions: str, category: str = None) -> str:
    """Infer technique from instruction text."""
    if not instructions:
        return "unknown"

    instructions_lower = instructions.lower()

    # Priority order matters
    if "shake" in instructions_lower or "shaker" in instructions_lower:
        return "shake"
    elif "blend" in instructions_lower or "blender" in instructions_lower:
        return "blend"
    elif "stir" in instructions_lower or "stirred" in instructions_lower:
        return "stir"
    elif any(word in instructions_lower for word in ["build", "pour", "layer", "float"]):
        return "build"

    # Category-based inference
    if category:
        cat_lower = category.lower()
        if "shot" in cat_lower or "shooter" in cat_lower:
            return "build"

    return "unknown"


def enhance_cocktail(cocktail_gold: Dict, cocktail_raw: Dict) -> Dict:
    """Enhance gold cocktail with data from raw source."""
    enhanced = cocktail_gold.copy()

    # Add instructions if available
    if cocktail_raw.get("strInstructions"):
        enhanced["instructions"] = cocktail_raw["strInstructions"]

    # Re-infer technique if currently unknown
    if enhanced.get("technique") == "unknown" and "instructions" in enhanced:
        inferred = infer_technique(enhanced["instructions"], enhanced.get("category"))
        if inferred != "unknown":
            enhanced["technique"] = inferred

    # Fix volume issues
    fixed_ingredients = []
    for ing in enhanced.get("ingredients", []):
        ingredient_name = ing.get("ingredient", "").lower().strip()
        measure_ml = ing.get("measure_ml", 0.0)
        raw_measure = ing.get("raw_measure", "")

        # If measure is 0 and it's a garnish, mark as garnish
        if measure_ml == 0.0:
            if any(garnish in ingredient_name for garnish in GARNISHES):
                ing["measure_ml"] = 0.0
                ing["is_garnish"] = True
            else:
                # Try to re-parse the raw measure
                reparsed = parse_measure(raw_measure)
                if reparsed > 0:
                    ing["measure_ml"] = reparsed
                else:
                    # If still 0, mark as "to taste" or garnish
                    if any(word in raw_measure.lower() for word in ["to taste", "fill", "top", "garnish"]):
                        ing["measure_ml"] = 0.0
                        ing["is_garnish"] = True
                    else:
                        # Assume small amount (e.g., 5ml)
                        ing["measure_ml"] = 5.0

        fixed_ingredients.append(ing)

    enhanced["ingredients"] = fixed_ingredients

    return enhanced


def load_datasets():
    """Load gold and raw datasets."""
    gold_path = Path("data/gold/cocktails.json")
    raw_path = Path("data/interim/cocktaildb_merged.json")

    gold_cocktails = json.loads(gold_path.read_text()) if gold_path.exists() else []

    raw_data = json.loads(raw_path.read_text()) if raw_path.exists() else {"drinks": []}
    raw_cocktails = raw_data.get("drinks", [])

    # Create lookup by name
    raw_lookup = {drink["strDrink"].lower().strip(): drink for drink in raw_cocktails}

    return gold_cocktails, raw_lookup


def curate_dataset():
    """Curate the gold dataset with enhancements."""
    print("Loading datasets...")
    gold_cocktails, raw_lookup = load_datasets()

    print(f"Processing {len(gold_cocktails)} cocktails...")

    curated = []
    stats = {
        "total": len(gold_cocktails),
        "technique_updated": 0,
        "volume_fixed": 0,
        "instructions_added": 0
    }

    for cocktail in gold_cocktails:
        name = cocktail.get("name", "").lower().strip()

        # Find matching raw cocktail
        raw_cocktail = raw_lookup.get(name)

        if raw_cocktail:
            original_technique = cocktail.get("technique")
            had_instructions = "instructions" in cocktail
            vol_issues_before = sum(1 for i in cocktail.get("ingredients", []) if i.get("measure_ml", 0) == 0.0)

            enhanced = enhance_cocktail(cocktail, raw_cocktail)

            # Track stats
            if enhanced.get("technique") != original_technique and enhanced.get("technique") != "unknown":
                stats["technique_updated"] += 1

            if "instructions" in enhanced and not had_instructions:
                stats["instructions_added"] += 1

            vol_issues_after = sum(1 for i in enhanced.get("ingredients", []) if i.get("measure_ml", 0) == 0.0 and not i.get("is_garnish"))
            if vol_issues_after < vol_issues_before:
                stats["volume_fixed"] += 1

            curated.append(enhanced)
        else:
            curated.append(cocktail)

    # Save curated dataset
    output_path = Path("data/gold/cocktails_curated.json")
    output_path.write_text(json.dumps(curated, indent=2), encoding='utf-8')

    print(f"\nCuration complete!")
    print(f"  Total cocktails: {stats['total']}")
    print(f"  Techniques updated: {stats['technique_updated']}")
    print(f"  Instructions added: {stats['instructions_added']}")
    print(f"  Volume issues fixed: {stats['volume_fixed']}")
    print(f"\nSaved to: {output_path}")

    return curated, stats


if __name__ == "__main__":
    curated, stats = curate_dataset()
