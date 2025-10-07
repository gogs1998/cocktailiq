ALIASES = {
    "lime juice": ["fresh lime", "lime", "lime cordial", "key lime", "fresh lime juice"],
    "lemon juice": ["fresh lemon", "lemon", "fresh lemon juice"],
    "simple syrup": ["sugar syrup", "gomme", "syrup", "1:1 syrup", "rich syrup", "2:1 syrup"],
    "club soda": ["soda water", "soda", "carbonated water", "sparkling water"],
    "whiskey": ["whisky", "scotch", "bourbon", "irish whiskey", "rye", "tennessee whiskey"],
    "sweet vermouth": ["vermouth rosso", "vermouth", "rosso vermouth"],
    "dry vermouth": ["vermouth bianco", "vermouth", "bianco vermouth"],
    "orange juice": ["oj", "fresh orange", "orange", "fresh orange juice"],
    "grapefruit juice": ["grapefruit", "fresh grapefruit juice"],
    "agave syrup": ["agave nectar"],
    "honey": ["honey syrup", "honey water"],
    "maple syrup": ["maple"],
    "triple sec": ["cointreau", "orange liqueur"],
    "orange curacao": ["curaçao orange", "orange curaçao", "curacao"],
    "lillet": ["lillet blanc", "kina lillet"],
    "sherry": ["fino sherry", "oloroso sherry", "amontillado sherry"],
    "port": ["porto", "ruby port", "tawny port"],
    "tonic water": ["tonic"],
    "ginger ale": ["ginger soda"],
}

def canonical(name: str) -> str:
    n = name.strip().lower()
    for canon, variants in ALIASES.items():
        if n == canon or n in variants:
            return canon
    return n
