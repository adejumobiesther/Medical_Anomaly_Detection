from __future__ import annotations

import numpy as np
import pandas as pd


def empirical_percentile(values: np.ndarray, sorted_reference: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    reference = np.asarray(sorted_reference, dtype=float)
    reference = reference[np.isfinite(reference)]
    if reference.size == 0:
        return np.full(values.shape, np.nan, dtype=float)
    reference.sort()
    left = np.searchsorted(reference, values, side="left")
    right = np.searchsorted(reference, values, side="right")
    return (left + 0.5 * (right - left) + 0.5) / (reference.size + 1)


def provider_all_rows_valid(df: pd.DataFrame, row_valid: pd.Series) -> pd.Series:
    valid_by_provider = row_valid.groupby(df["npi"], observed=True).all()
    return df["npi"].map(valid_by_provider).fillna(False)


def clean_finite(value):
    if value is None:
        return None
    try:
        if pd.isna(value) or not np.isfinite(value):
            return None
    except TypeError:
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value
