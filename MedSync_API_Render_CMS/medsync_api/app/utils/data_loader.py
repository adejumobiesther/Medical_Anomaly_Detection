from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.constants import COLUMN_ALIASES, CORE_FIELDS, NUMERIC_FIELDS, VIEW_DEFINITIONS


class InputValidationError(ValueError):
    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details or {}


def _canonical_source_map(columns: list[str] | pd.Index) -> dict[str, str]:
    available = set(map(str, columns))
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        source = next((candidate for candidate in aliases if candidate in available), None)
        if source is not None:
            mapping[canonical] = source
    return mapping


def _normalize_npi(series: pd.Series) -> pd.Series:
    # Avoid the common 1234567890.0 artifact when a CSV parser inferred float.
    out = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    source_map = _canonical_source_map(df.columns)
    rename_map = {source: canonical for canonical, source in source_map.items()}
    out = df.rename(columns=rename_map).copy()

    keep = [column for column in COLUMN_ALIASES if column in out.columns]
    out = out[keep].copy()

    if "npi" in out:
        out["npi"] = _normalize_npi(out["npi"])
    for column in ["provider_type", "entity_type", "state", "hcpcs_code"]:
        if column in out:
            out[column] = out[column].astype("string").str.strip()
    if "state" in out:
        out["state"] = out["state"].str.upper()
    if "hcpcs_code" in out:
        out["hcpcs_code"] = out["hcpcs_code"].str.upper()

    for column in NUMERIC_FIELDS:
        if column in out:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def load_csv(path: str | Path, canonical_fields: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in {".csv", ".txt"}:
        raise InputValidationError("MedSync currently accepts CSV target/reference files.")
    header = pd.read_csv(path, nrows=0).columns
    source_map = _canonical_source_map(header)
    selected = source_map if canonical_fields is None else {
        key: source_map[key] for key in canonical_fields if key in source_map
    }
    usecols = sorted(set(selected.values()))
    if not usecols:
        raise InputValidationError("No recognized MedSync/CMS columns were found in the CSV.")
    return normalize_dataframe(pd.read_csv(path, usecols=usecols, low_memory=False))


def load_csv_bytes(content: bytes) -> pd.DataFrame:
    try:
        raw = pd.read_csv(BytesIO(content), low_memory=False)
    except Exception as exc:  # pandas raises several parser/decode exceptions
        raise InputValidationError(f"Could not parse the uploaded CSV: {exc}") from exc
    return normalize_dataframe(raw)


def add_peer_group(df: pd.DataFrame, *, copy: bool = True) -> pd.DataFrame:
    missing = [column for column in CORE_FIELDS if column not in df.columns]
    if missing:
        raise InputValidationError(
            "Target data is missing required provider identity/peer fields.",
            {"missing_core_fields": missing},
        )

    out = df.copy() if copy else df
    required_values_missing = {
        col: int(out[col].isna().sum()) for col in CORE_FIELDS if out[col].isna().any()
    }
    if required_values_missing:
        raise InputValidationError(
            "Provider identity/peer fields contain missing values.",
            {"missing_value_counts": required_values_missing},
        )

    # The research notebook established provider type + entity + state as the peer definition.
    out["peer_group"] = (
        out["provider_type"].astype(str)
        + "||"
        + out["entity_type"].astype(str)
        + "||"
        + out["state"].astype(str)
    )
    return out


def validate_provider_metadata_consistency(df: pd.DataFrame) -> None:
    conflicts: dict[str, int] = {}
    for column in ["provider_type", "entity_type", "state"]:
        counts = df.groupby("npi", dropna=False)[column].nunique(dropna=False)
        n_conflicts = int((counts > 1).sum())
        if n_conflicts:
            conflicts[column] = n_conflicts
    if conflicts:
        raise InputValidationError(
            "A provider must have one provider type, entity type, and state within an upload.",
            {"provider_metadata_conflicts": conflicts},
        )


def inspect_target_dataframe(
    df: pd.DataFrame, *, copy: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    missing_core = [column for column in CORE_FIELDS if column not in df.columns]
    if missing_core:
        raise InputValidationError(
            "Target data is missing fields needed to map providers to CMS peers.",
            {
                "missing_core_fields": missing_core,
                "required_core_fields": CORE_FIELDS,
            },
        )
    if df.empty:
        raise InputValidationError("The uploaded CSV contains no rows.")

    prepared = add_peer_group(df, copy=copy)
    validate_provider_metadata_consistency(prepared)

    available_views: list[str] = []
    unavailable_views: dict[str, dict[str, Any]] = {}
    for key, spec in VIEW_DEFINITIONS.items():
        missing = [field for field in spec["required_fields"] if field not in prepared.columns]
        if missing:
            unavailable_views[key] = {
                "name": spec["name"],
                "missing_fields": missing,
            }
        else:
            available_views.append(key)

    if not available_views:
        raise InputValidationError(
            "The upload has provider peer fields, but none of the three scoring views can run.",
            {"unavailable_views": unavailable_views},
        )

    provider_count = int(prepared["npi"].nunique())
    return prepared, {
        "row_count": int(len(prepared)),
        "provider_count": provider_count,
        "columns_recognized": [column for column in COLUMN_ALIASES if column in prepared.columns],
        "available_views": available_views,
        "unavailable_views": unavailable_views,
    }


def validate_reference_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Reference builds can involve ~10M rows; avoid an unnecessary full-frame copy.
    prepared, inspection = inspect_target_dataframe(df, copy=False)
    missing_views = set(VIEW_DEFINITIONS) - set(inspection["available_views"])
    if missing_views:
        details = {
            key: inspection["unavailable_views"][key]
            for key in sorted(missing_views)
        }
        raise InputValidationError(
            "The CMS reference must contain fields for all three scoring views.",
            {"unavailable_views": details},
        )
    # These columns have low cardinality in CMS and are repeated millions of times.
    # Categoricals substantially reduce memory during the one-time reference build.
    for column in ["provider_type", "entity_type", "state", "hcpcs_code", "peer_group"]:
        prepared[column] = prepared[column].astype("category")
    return prepared


def finite_nonnegative(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.notna() & np.isfinite(values) & (values >= 0)
