"""Reusable configuration for the delta-GPS training pipeline.

This module keeps research-specific dataset filters and tabular categories out
of the training logic so the public codebase is easier to understand and
maintain.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from utils.tabular_utils import NUMERICAL, NUMERICAL_ZERO_IGNORED, ORDINAL, BINARY, CATEGORICAL

EXCLUDED_SIDE = {
    "left_kinematics",
    "left_kinematics_count",
    "left_gps",
    "right_gps",
    "right_kinematics",
    "right_kinematics_count",
}

EXCLUDED_BASE = {
    "traitements_details",
    "session_id",
}

ETIOLOGIES = {
    "Autre": 0,
    "AVC": 1,
    "DM": 2,
    "Hypoxie": 3,
    "Infection": 4,
    "Malformation": 5,
    "Prematurite": 6,
    "TC": 7,
}

FEATURE_TYPE_MAP = [
    (NUMERICAL, 0),
    (NUMERICAL_ZERO_IGNORED, 1),
    (ORDINAL, 2),
    (BINARY, 3),
    (CATEGORICAL, 4),
]

TABULAR_KEY_CATEGORY_PATTERNS = {
    "strength": ["force", "selectivity", "boyd"],
    "ROM": [
        "adductus",
        "adduction",
        "flexion",
        "extension",
        "rotation",
        "abduction",
        "rot",
        "poplite",
        "axe",
        "dislocation",
        "anteversion",
        "boneabnormality","foot", "hip", "knee", "ankle" #be careful, variables in other categories may contain these substrings, but they are not ROM variables
    ],
    "STP": [
        "swing",
        "stance",
        "cycle",
        "width",
        "length",
        "cadence",
        "step",
        "speed",
        "duration",
    ],
    "spasticity": ["ashworth", "tardieu", "spasticity"],
    "functional": [
        "functional",
        "gillette",
        "mobilite",
        "fac",
        "perimetre",
        "palisano",
        "aides_techniques",
    ],
    "metadata": ["age", "sexe", "cause", "ms_d", "ms_g", "mi_d", "mi_g"],
}

CATEGORY_BITS = {cat: 2**i for i, cat in enumerate(TABULAR_KEY_CATEGORY_PATTERNS)}

CATEGORY_COLORS = {
    "strength": "#e41a1c",
    "ROM": "#377eb8",
    "STP": "#4daf4a",
    "spasticity": "#984ea3",
    "functional": "#ff7f00",
    "metadata": "#a65628",
    "unknown": "#999999",
}


def decode_categories(mask: int):
    """Convert an integer category bitmask into the active sub-dictionaries."""
    return {
        cat: patterns
        for cat, patterns in TABULAR_KEY_CATEGORY_PATTERNS.items()
        if mask & CATEGORY_BITS.get(cat, 0)
    }


def normalize_category_list(categories: Optional[Iterable[str]]):
    """Normalize a category list to a lowercase list of strings."""
    if categories is None:
        return None
    if isinstance(categories, str):
        categories = [c.strip().lower() for c in categories.split(",") if c.strip()]
    elif isinstance(categories, (list, tuple)):
        categories = [str(c).strip().lower() for c in categories if str(c).strip()]
    else:
        return None
    if not categories:
        return None
    return categories


def get_key_categories(key: str):
    """Return the category names matching a tabular feature key."""
    key_lower = key.lower()
    matched = [
        category.lower()
        for category, patterns in TABULAR_KEY_CATEGORY_PATTERNS.items()
        if any(pattern in key_lower for pattern in patterns)
    ]
    return matched or ["other"]


def apply_tabular_category_filter(keys, include_categories=None, exclude_categories=None):
    """Filter feature keys by include/exclude categories."""
    include = normalize_category_list(include_categories)
    exclude = normalize_category_list(exclude_categories)
    if include is not None:
        keys = [k for k in keys if any(cat in include for cat in get_key_categories(k))]
    if exclude is not None:
        keys = [k for k in keys if not any(cat in exclude for cat in get_key_categories(k))]
    return keys


def categorize_feature_key(feature_key, patterns=None):
    """Return the first category matching a feature key in a case-insensitive way."""
    if patterns is None:
        patterns = TABULAR_KEY_CATEGORY_PATTERNS
    key_lower = feature_key.lower()
    for category, substrings in patterns.items():
        if any(sub in key_lower for sub in substrings):
            return category
    return "unknown"


def get_tabular_feature_type_id(key: str) -> int:
    """Resolve the feature type ID for a tabular feature key."""
    for feature_list, type_id in FEATURE_TYPE_MAP:
        if any(elem in key for elem in feature_list):
            return type_id
    return -1
