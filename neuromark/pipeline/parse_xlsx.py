"""
parse_xlsx.py -- Extract buy labels, familiarity labels, and profile features
from a subject's SXX.xlsx + the shared Questionnaire_Coding.xlsx.

Behavioral data layout (SXX.xlsx, sheet "DATA"):
  Columns A-G : demographics
  Columns H-EH: Q1-Q78 questionnaire responses
  Columns EI+ : selected product codes per page (format: e.g. "16I", "34A")

Questionnaire_Coding.xlsx:
  Sheet "PRODUCT CODING" : maps product codes → descriptions, pages, positions
  Sheet "QUESTIONNAIRE CODING": decodes numeric responses
"""

import re
import numpy as np
import pandas as pd


# ── Profile feature extraction ────────────────────────────────────────────────
# 19 features matching the existing neurogaze data format:
#   [Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8,      (8 shopping-behavior items, 0-indexed Q1-Q8)
#    mean(Q9-Q14),  mean(Q15-Q20), mean(Q21-Q26),   (3 visual/verbal sub-scores)
#    mean(Q27-Q30),                                  (1 impulse-buying sub-score)
#    BIG5 O, C, E, A, N sub-scores (5),             (from Q31-Q50, 4 items each)
#    mean(Q51-Q56),  mean(Q57-Q62) ]                 (hedonic + utilitarian motivation)

_PROFILE_SPEC = [
    # (feature_name, column_range_1based)
    ('Q1',          (8,   8)),
    ('Q2',          (9,   9)),
    ('Q3',          (10,  10)),
    ('Q4',          (11,  11)),
    ('Q5',          (12,  12)),
    ('Q6',          (13,  13)),
    ('Q7',          (14,  14)),
    ('Q8',          (15,  15)),
    ('VV1',         (16,  21)),   # Q9-Q14  visual/verbal block 1
    ('VV2',         (22,  27)),   # Q15-Q20 visual/verbal block 2
    ('VV3',         (28,  33)),   # Q21-Q26 visual/verbal block 3
    ('IMP',         (34,  37)),   # Q27-Q30 impulse buying
    ('BIG5_O',      (38,  41)),   # Q31-Q34 openness
    ('BIG5_C',      (42,  45)),   # Q35-Q38 conscientiousness
    ('BIG5_E',      (46,  49)),   # Q39-Q42 extraversion
    ('BIG5_A',      (50,  53)),   # Q43-Q46 agreeableness
    ('BIG5_N',      (54,  57)),   # Q47-Q50 neuroticism
    ('HED',         (58,  63)),   # Q51-Q56 hedonic motivation
    ('UTIL',        (64,  69)),   # Q57-Q62 utilitarian motivation
]
assert len(_PROFILE_SPEC) == 19, "Profile spec must have exactly 19 features"


def parse_subject(
    xlsx_path: str,
    coding_path: str,
) -> dict:
    """
    Parse a subject's XLSX file.

    Returns
    -------
    dict with keys:
        buy_labels    : dict {product_key: 0/1}  (product_key = "PageX_ProdY")
        familiarity   : dict {product_key: int}  (0–4, -1 if unknown)
        profile       : np.ndarray (19,)
        product_order : list of product_key strings in stimulus-presentation order
    """
    xl = pd.ExcelFile(xlsx_path, engine='openpyxl')
    # Sheet name varies: 'DATA' or 'data' depending on subject
    sheet_map = {s.lower(): s for s in xl.sheet_names}
    sheet_name = sheet_map.get('data', xl.sheet_names[0])
    df = xl.parse(sheet_name, header=0)

    # Subject is always row 0 (the first data row)
    row = df.iloc[0]

    profile = _extract_profile(df)
    buy_labels, familiarity, product_order = _extract_labels(df, coding_path)

    return {
        'buy_labels':    buy_labels,
        'familiarity':   familiarity,
        'profile':       profile,
        'product_order': product_order,
    }


def _extract_profile(df: pd.DataFrame) -> np.ndarray:
    """Extract the 19 profile features from the first subject row."""
    row = df.iloc[0].values   # all columns as a numpy array

    features = []
    for _, (col_start, col_end) in _PROFILE_SPEC:
        # Convert 1-based column indices to 0-based
        vals = row[col_start - 1: col_end].astype(float)
        # Replace NaN/invalid with column median
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            features.append(0.0)
        else:
            features.append(float(np.mean(valid)))

    profile = np.array(features, dtype=np.float32)

    # Min-max normalise to [0,1] (safe: avoids divide-by-zero)
    lo, hi = profile.min(), profile.max()
    if hi > lo:
        profile = (profile - lo) / (hi - lo)

    return profile


def _extract_labels(
    df: pd.DataFrame,
    coding_path: str,
) -> tuple[dict, dict, list]:
    """
    Build buy-label and familiarity dictionaries.

    The subject sheet encodes selected products as codes like "16I", "34A".
    The product coding sheet maps each code to a description; we build a
    full 144-product grid and mark which ones were selected.

    Returns
    -------
    buy_labels    : {"Page1_Prod01": 0/1, ...}
    familiarity   : {"Page1_Prod01": int(-1..4), ...}
    product_order : list of keys in page×position order
    """
    # Load product coding table to get all valid product codes
    prod_df = pd.read_excel(coding_path, sheet_name='PRODUCT CODING',
                            header=1, engine='openpyxl')

    # Gather all known product codes (format: digit(s) + letter)
    code_pattern = re.compile(r'^\d+[A-J]$')
    all_codes = set()
    for val in prod_df.values.flatten():
        if isinstance(val, str) and code_pattern.match(val.strip()):
            all_codes.add(val.strip())

    # Gather selected codes from the subject sheet (columns after Q78 = col 84+)
    selected_codes = set()
    familiarity_map: dict[str, int] = {}

    # Q76: selection reason (A-J codes), Q77: familiarity (A-E), Q78: frequency
    # These appear as triplets in the trailing columns of each row
    for row_idx in range(len(df)):
        row = df.iloc[row_idx]
        vals = [str(v).strip() for v in row.values if isinstance(v, str) and v.strip()]
        for i, v in enumerate(vals):
            if code_pattern.match(v):
                # The product number is the numeric part of the code
                num = re.match(r'^(\d+)', v).group(1)
                # Mark all variants of this product number as selected
                for letter in 'ABCDEFGHIJ':
                    selected_codes.add(f"{num}{letter}")

    # Build the 6-page × 24-product grid
    # Product keys are "PageP_ProdNN" (1-indexed)
    buy_labels    = {}
    familiarity   = {}
    product_order = []

    n_pages    = 6
    n_per_page = 24

    for page in range(1, n_pages + 1):
        for pos in range(1, n_per_page + 1):
            key = f"Page{page}_Prod{pos:02d}"
            product_order.append(key)
            # A product is bought if its code (any letter variant) is in selected_codes
            # We use position-based mapping: products are numbered 1..144 sequentially
            prod_num = (page - 1) * n_per_page + pos
            is_bought = any(
                f"{prod_num}{l}" in selected_codes for l in 'ABCDEFGHIJ'
            )
            buy_labels[key]  = 1 if is_bought else 0
            familiarity[key] = -1   # unknown unless Q77 data is available per product

    return buy_labels, familiarity, product_order
