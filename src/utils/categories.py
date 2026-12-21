"""Keyword-based product category mapping (the raw data has no category column)."""

from __future__ import annotations

import re

import pandas as pd

# Order matters: the first matching category wins.
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "christmas": ["CHRISTMAS", "XMAS", "SANTA", "ADVENT", "REINDEER", "SNOWMAN", "SNOWFLAKE"],
    "lighting": ["LIGHT", "TEALIGHT", "LANTERN", "CANDLE", "LAMP"],  # no bare "HOLDER": key / card / toothbrush holders are not lighting
    "bags": ["BAG", "BASKET", "PURSE", "WALLET", "SHOPPER"],
    "kitchen": ["MUG", "CUP", "TEACUP", "PLATE", "BOWL", "TEAPOT", "CAKE", "JAR", "SPOON", "BAKING", "LUNCH", "BOTTLE", "TEA ", "KITCHEN"],
    "stationery_gifts": ["CARD", "NOTEBOOK", "PENCIL", "PEN ", "WRAP", "GIFT", "STICKER", "PAPER", "BOX", "TAG", "RIBBON"],
    "home_decor": ["FRAME", "CUSHION", "SIGN", "HEART", "DOORMAT", "CLOCK", "MIRROR", "DECORATION", "VINTAGE", "HOOK", "HANGING"],
}
CATEGORIES: list[str] = [*CATEGORY_KEYWORDS.keys(), "other"]

# A keyword must START a word (prefix match). Plain substring matching mis-files products: "TAG" matched inside VINTAGE
# (so the "VINTAGE" home_decor keyword could never win), "SIGN" inside DESIGN and "PEN " inside OPEN.
_PATTERNS: dict[str, re.Pattern[str]] = {
    cat: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + ")") for cat, words in CATEGORY_KEYWORDS.items()
}


def categorize(description: str | float | None) -> str:
    """Map a product description to one of :data:`CATEGORIES`."""
    if not isinstance(description, str):
        return "other"
    text = description.upper() + " "
    for category, pattern in _PATTERNS.items():
        if pattern.search(text):
            return category
    return "other"


def categorize_series(desc: pd.Series) -> pd.Series:
    """Vectorised-ish categorisation: categorise unique descriptions once, then map."""
    lookup = {d: categorize(d) for d in desc.dropna().unique()}
    return desc.map(lookup).fillna("other")
