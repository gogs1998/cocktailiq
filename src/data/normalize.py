from __future__ import annotations

import re
from typing import Optional, Tuple


FRACTION_PATTERN = re.compile(r"(?P<a>\d+)\s+(?P<b>\d+)/(\d+)")
NUMBER_PATTERN = re.compile(r"([-+]?\d*\.?\d+(?:/\d+)?)")


UNIT_TO_ML = {
    # volume
    "ml": 1.0,
    "milliliter": 1.0,
    "milliliters": 1.0,
    "l": 1000.0,
    "liter": 1000.0,
    "litre": 1000.0,
    "oz": 29.5735,
    "ounce": 29.5735,
    "ounces": 29.5735,
    "fl oz": 29.5735,
    "tsp": 4.92892,
    "teaspoon": 4.92892,
    "teaspoons": 4.92892,
    "tbsp": 14.7868,
    "tablespoon": 14.7868,
    "tablespoons": 14.7868,
    "dash": 0.92,  # typical bar dash ~ 1/32 oz
    "dashes": 0.92,
    "drop": 0.05,
    "drops": 0.05,
    "barspoon": 5.0,
    "bar spoon": 5.0,
    "barspoons": 5.0,
    "splash": 3.7,
    "splashes": 3.7,
    # fallbacks
    "part": 30.0,
    "parts": 30.0,
}


def _parse_mixed_fraction(text: str) -> Optional[float]:
    match = FRACTION_PATTERN.fullmatch(text.strip())
    if not match:
        return None
    a = float(match.group("a"))
    b, c = match.group("b").split("/")
    return a + (float(b) / float(c))


def _parse_fraction(text: str) -> Optional[float]:
    if "/" in text and not text.strip().endswith("/"):
        try:
            num, den = text.split("/")
            return float(num) / float(den)
        except Exception:
            return None
    return None


def parse_quantity(text: str) -> Optional[float]:
    """Parse a numeric quantity possibly containing fractions like '1 1/2' or '1/2'.

    Returns float or None if no numeric quantity found.
    """
    if not text:
        return None
    t = text.strip().lower()
    # Try mixed fraction
    mf = _parse_mixed_fraction(t)
    if mf is not None:
        return mf
    # Try simple fraction
    fr = _parse_fraction(t)
    if fr is not None:
        return fr
    # Fallback: first number in string
    m = NUMBER_PATTERN.search(t)
    if not m:
        return None
    val = m.group(1)
    # Handle standalone fraction token like '3/4'
    if "/" in val:
        return _parse_fraction(val)
    try:
        return float(val)
    except Exception:
        return None


def normalize_measure_to_ml(measure_text: str) -> Tuple[float, str]:
    """Normalize a measure string like '1 1/2 oz', '30 ml', '2 dashes' to (ml, unit).

    If unit not recognized but a number is present, assume 'parts' (30 ml per part).
    If no number, returns (0.0, 'unknown').
    """
    if not measure_text:
        return 0.0, "unknown"
    t = measure_text.strip().lower()
    qty = parse_quantity(t)
    if qty is None:
        return 0.0, "unknown"

    # Identify unit token(s)
    unit = ""
    # Common multi-word first
    for u in ["fl oz", "bar spoon"]:
        if u in t:
            unit = u
            break
    if not unit:
        tokens = re.sub(r"[^a-zA-Z\s]", " ", t).split()
        for tok in tokens[1:]:  # skip the first which is likely the number
            if tok in UNIT_TO_ML:
                unit = tok
                break
    if not unit:
        unit = "part"

    ml = qty * UNIT_TO_ML.get(unit, UNIT_TO_ML["part"])
    return float(ml), unit


def safe_normalize_measure(measure_text: Optional[str]) -> float:
    """Convenience wrapper returning ml only (float)."""
    ml, _ = normalize_measure_to_ml(measure_text or "")
    return ml



