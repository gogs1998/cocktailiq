"""Data quality analysis for CocktailIQ gold dataset."""
import json
from pathlib import Path
from collections import Counter, defaultdict
import re


def load_data():
    """Load all data files."""
    gold_path = Path("data/gold/cocktails.json")
    flavor_path = Path("data/processed/flavordb_join.json")

    cocktails = json.loads(gold_path.read_text()) if gold_path.exists() else []
    flavordb = json.loads(flavor_path.read_text()) if flavor_path.exists() else {}

    return cocktails, flavordb


def analyze_techniques(cocktails):
    """Analyze technique tag distribution."""
    techniques = Counter(c.get("technique", "missing") for c in cocktails)
    return techniques


def analyze_volumes(cocktails):
    """Check volume normalization quality."""
    issues = []
    for i, cocktail in enumerate(cocktails):
        name = cocktail.get("name", f"cocktail_{i}")
        for ing in cocktail.get("ingredients", []):
            ml = ing.get("measure_ml")
            raw = ing.get("raw_measure", "")

            if ml is None:
                issues.append(f"{name}: Missing measure_ml for {ing.get('ingredient')}")
            elif ml < 0.01 and "dash" not in raw.lower() and "drop" not in raw.lower():
                issues.append(f"{name}: Suspiciously small volume {ml} ml for {ing.get('ingredient')}")
            elif ml > 500:
                issues.append(f"{name}: Suspiciously large volume {ml} ml for {ing.get('ingredient')}")

    return issues


def analyze_ingredient_names(cocktails):
    """Find ingredient name variations that need aliases."""
    ingredients = defaultdict(set)

    for cocktail in cocktails:
        for ing in cocktail.get("ingredients", []):
            name = ing.get("ingredient", "").strip().lower()
            ingredients[name].add(cocktail.get("name"))

    # Find similar ingredient names that might be duplicates
    potential_aliases = []
    ingredient_list = sorted(ingredients.keys())

    for i, ing1 in enumerate(ingredient_list):
        for ing2 in ingredient_list[i+1:]:
            # Simple similarity heuristics
            if ing1 in ing2 or ing2 in ing1:
                potential_aliases.append((ing1, ing2))
            elif ing1.replace(" ", "") == ing2.replace(" ", ""):
                potential_aliases.append((ing1, ing2))

    return dict(ingredients), potential_aliases


def analyze_chemistry_coverage(cocktails, flavordb):
    """Check FlavorDB compound coverage."""
    ingredient_names = set()
    for cocktail in cocktails:
        for ing in cocktail.get("ingredients", []):
            ingredient_names.add(ing.get("ingredient", "").strip().lower())

    # Normalize flavordb keys
    flavordb_normalized = {k.strip().lower(): v for k, v in flavordb.items()}

    covered = ingredient_names & flavordb_normalized.keys()
    missing = ingredient_names - flavordb_normalized.keys()

    coverage_rate = len(covered) / len(ingredient_names) if ingredient_names else 0

    return {
        "total_ingredients": len(ingredient_names),
        "covered": len(covered),
        "missing": len(missing),
        "coverage_rate": coverage_rate,
        "missing_list": sorted(list(missing))[:50]  # Top 50 missing
    }


def infer_technique_from_instructions(cocktail):
    """Infer technique from instruction text."""
    instructions = cocktail.get("instructions", "").lower()

    # Simple keyword matching
    if "shake" in instructions or "shaker" in instructions:
        return "shake"
    elif "stir" in instructions or "stirred" in instructions:
        return "stir"
    elif "blend" in instructions or "blender" in instructions:
        return "blend"
    elif "build" in instructions or "pour" in instructions or "layer" in instructions:
        return "build"

    return "unknown"


def main():
    """Run all quality checks."""
    print("=" * 80)
    print("CocktailIQ Data Quality Analysis")
    print("=" * 80)

    cocktails, flavordb = load_data()

    print(f"\n[DATA] Dataset Overview")
    print(f"   Total cocktails: {len(cocktails)}")
    print(f"   Total FlavorDB ingredients: {len(flavordb)}")

    # Technique analysis
    print(f"\n[TECHNIQUE] Technique Distribution")
    techniques = analyze_techniques(cocktails)
    for tech, count in techniques.most_common():
        print(f"   {tech:15s}: {count:4d} ({count/len(cocktails)*100:.1f}%)")

    # Volume quality
    print(f"\n[VOLUME] Volume Normalization Issues")
    volume_issues = analyze_volumes(cocktails)
    if volume_issues:
        print(f"   Found {len(volume_issues)} issues:")
        for issue in volume_issues[:10]:
            print(f"   - {issue}")
        if len(volume_issues) > 10:
            print(f"   ... and {len(volume_issues) - 10} more")
    else:
        print("   OK - No volume issues found")

    # Ingredient names
    print(f"\n[INGREDIENTS] Ingredient Analysis")
    ingredients, aliases = analyze_ingredient_names(cocktails)
    print(f"   Unique ingredients: {len(ingredients)}")
    print(f"   Potential alias pairs: {len(aliases)}")
    if aliases:
        print(f"   Examples:")
        for a, b in aliases[:10]:
            print(f"   - '{a}' <-> '{b}'")

    # Chemistry coverage
    print(f"\n[CHEMISTRY] FlavorDB Chemistry Coverage")
    chem_coverage = analyze_chemistry_coverage(cocktails, flavordb)
    print(f"   Total ingredients: {chem_coverage['total_ingredients']}")
    print(f"   Covered: {chem_coverage['covered']} ({chem_coverage['coverage_rate']*100:.1f}%)")
    print(f"   Missing: {chem_coverage['missing']}")
    if chem_coverage['missing_list']:
        print(f"   Top missing ingredients:")
        for ing in chem_coverage['missing_list'][:15]:
            print(f"   - {ing}")

    # Technique inference potential
    print(f"\n[INFERENCE] Technique Inference from Instructions")
    unknown_cocktails = [c for c in cocktails if c.get("technique") == "unknown"]
    if unknown_cocktails:
        inferable = 0
        for cocktail in unknown_cocktails:
            inferred = infer_technique_from_instructions(cocktail)
            if inferred != "unknown":
                inferable += 1
        print(f"   Cocktails with 'unknown': {len(unknown_cocktails)}")
        print(f"   Potentially inferable: {inferable} ({inferable/len(unknown_cocktails)*100:.1f}%)")

    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)

    return {
        "techniques": techniques,
        "volume_issues": volume_issues,
        "ingredients": ingredients,
        "aliases": aliases,
        "chemistry_coverage": chem_coverage
    }


if __name__ == "__main__":
    results = main()
