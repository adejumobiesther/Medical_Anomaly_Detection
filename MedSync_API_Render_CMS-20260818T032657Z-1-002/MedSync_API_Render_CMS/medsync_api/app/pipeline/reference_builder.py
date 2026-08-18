from __future__ import annotations

from datetime import datetime, timezone
import gc
import platform
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from app.config import PipelineConfig
from app.constants import ARTIFACT_SCHEMA_VERSION, REFERENCE_ID, REFERENCE_NAME
from app.utils.data_loader import validate_reference_dataframe


VIEW1_FEATURES = ["js_divergence", "pct_service_volume_in_zero_peer_codes"]
VIEW2_BASE = [
    "log_total_services",
    "log_services_per_summed_beneficiary",
    "log_beneficiary_days_per_summed_beneficiary",
]
VIEW2_FEATURES = [f"{feature}_peer_z" for feature in VIEW2_BASE]


def _build_provider_meta(df: pd.DataFrame) -> pd.DataFrame:
    return df[["npi", "provider_type", "entity_type", "state", "peer_group"]].drop_duplicates("npi")


def _build_view2_provider(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby("npi", as_index=False, observed=True)
        .agg(
            total_services=("total_services", "sum"),
            sum_service_beneficiaries=("total_beneficiaries", "sum"),
            total_beneficiary_days=("total_beneficiary_days", "sum"),
        )
    )
    out["services_per_summed_beneficiary"] = out["total_services"] / out["sum_service_beneficiaries"]
    out["beneficiary_days_per_summed_beneficiary"] = out["total_beneficiary_days"] / out["sum_service_beneficiaries"]
    out["log_total_services"] = np.log1p(out["total_services"])
    out["log_services_per_summed_beneficiary"] = np.log1p(out["services_per_summed_beneficiary"])
    out["log_beneficiary_days_per_summed_beneficiary"] = np.log1p(out["beneficiary_days_per_summed_beneficiary"])
    return out


def _build_financial_provider(df: pd.DataFrame) -> pd.DataFrame:
    work = df[[
        "npi",
        "total_services",
        "avg_submitted_charge",
        "avg_medicare_payment_amount",
    ]].copy()
    work["submitted_total"] = work["avg_submitted_charge"] * work["total_services"]
    work["payment_total"] = work["avg_medicare_payment_amount"] * work["total_services"]
    fin = (
        work.groupby("npi", as_index=False, observed=True)
        .agg(
            total_services=("total_services", "sum"),
            total_submitted_charge=("submitted_total", "sum"),
            total_medicare_payment=("payment_total", "sum"),
        )
    )
    fin["payment_to_charge_ratio"] = fin["total_medicare_payment"] / fin["total_submitted_charge"]
    return fin


def build_reference_artifact(
    raw_df: pd.DataFrame,
    config: PipelineConfig | None = None,
    *,
    source_name: str = "CMS Medicare Part B 2024 Provider & Service CSV",
) -> dict[str, Any]:
    config = config or PipelineConfig()
    df = validate_reference_dataframe(raw_df)

    provider_meta = _build_provider_meta(df)
    peer_sizes = provider_meta.groupby("peer_group", observed=True)["npi"].nunique().astype(int)
    eligible_peers = peer_sizes[peer_sizes >= config.min_peer_size]

    if eligible_peers.empty:
        raise ValueError("No CMS peer groups meet the configured minimum peer size.")

    # ---------------------------
    # View 1: provider HCPCS mix
    # Vectorized equivalent of the notebook's leave-one-out JS calculation.
    # This avoids creating a huge dense provider x HCPCS matrix.
    # ---------------------------
    v1_rows = df.loc[
        df["hcpcs_code"].notna()
        & df["total_services"].notna()
        & np.isfinite(df["total_services"])
        & (df["total_services"] >= 0),
        ["npi", "peer_group", "hcpcs_code", "total_services"],
    ]
    profile = (
        v1_rows.groupby(["npi", "peer_group", "hcpcs_code"], as_index=False, observed=True)["total_services"]
        .sum()
    )
    provider_totals = profile.groupby("npi", observed=True)["total_services"].transform("sum")
    profile = profile.loc[provider_totals > 0].copy()
    provider_totals = profile.groupby("npi", observed=True)["total_services"].transform("sum")
    profile["p"] = profile["total_services"] / provider_totals

    peer_code = (
        profile.groupby(["peer_group", "hcpcs_code"], as_index=False, observed=True)["p"]
        .sum()
        .rename(columns={"p": "sum_provider_proportions"})
    )
    peer_size_map = {str(key): int(value) for key, value in peer_sizes.items()}
    peer_code["peer_size"] = peer_code["peer_group"].astype(str).map(peer_size_map).astype(float)
    peer_code["peer_avg_proportion"] = peer_code["sum_provider_proportions"] / peer_code["peer_size"]
    peer_profile_frame = peer_code.loc[
        peer_code["peer_group"].isin(eligible_peers.index),
        ["peer_group", "hcpcs_code", "peer_avg_proportion"],
    ].copy()
    # A MultiIndex Series avoids repeating long peer-group strings in the deployed artifact.
    peer_profile = peer_profile_frame.set_index(["peer_group", "hcpcs_code"])[
        "peer_avg_proportion"
    ].astype(np.float32)
    if not peer_profile.index.is_unique:
        raise ValueError("CMS View 1 peer profile contains duplicate peer/code keys.")

    profile = profile.merge(
        peer_code[["peer_group", "hcpcs_code", "sum_provider_proportions", "peer_size"]],
        on=["peer_group", "hcpcs_code"],
        how="left",
        validate="many_to_one",
    )
    profile = profile.loc[profile["peer_size"] >= config.min_peer_size].copy()
    profile["q"] = (
        profile["sum_provider_proportions"] - profile["p"]
    ) / (profile["peer_size"] - 1)
    profile["m"] = (profile["p"] + profile["q"]) / 2.0

    p_term = np.zeros(len(profile), dtype=float)
    q_term = np.zeros(len(profile), dtype=float)
    p = profile["p"].to_numpy(dtype=float)
    q = profile["q"].to_numpy(dtype=float)
    m = profile["m"].to_numpy(dtype=float)
    mask_p = p > 0
    mask_q = q > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        p_term[mask_p] = p[mask_p] * np.log2(p[mask_p] / m[mask_p])
        q_term[mask_q] = q[mask_q] * np.log2(q[mask_q] / m[mask_q])
    profile["js_used_contribution"] = 0.5 * (p_term + q_term)
    profile["zero_peer_volume"] = np.where(q <= 1e-12, p, 0.0)

    v1 = (
        profile.groupby(["npi", "peer_group", "peer_size"], as_index=False, observed=True)
        .agg(
            js_used=("js_used_contribution", "sum"),
            q_on_provider_codes=("q", "sum"),
            pct_service_volume_in_zero_peer_codes=("zero_peer_volume", "sum"),
        )
    )
    # For reference HCPCS codes the provider did not use, p=0 and the JS contribution is 0.5*q.
    v1["js_divergence"] = v1["js_used"] + 0.5 * np.clip(1.0 - v1["q_on_provider_codes"], 0.0, 1.0)

    v1_model = IsolationForest(
        n_estimators=config.n_estimators,
        max_samples="auto",
        contamination="auto",
        random_state=config.random_state,
        n_jobs=-1,
    )
    v1_model.fit(v1[VIEW1_FEATURES])
    v1_raw = -v1_model.decision_function(v1[VIEW1_FEATURES])
    v1_raw_sorted = np.sort(v1_raw.astype(np.float32))
    n_view1_reference_providers = int(len(v1_raw_sorted))

    del profile, v1_rows, peer_code, peer_profile_frame, v1
    gc.collect()

    # Build provider-level utilization only after View 1 intermediates are freed.
    v2 = _build_view2_provider(df).merge(
        provider_meta[["npi", "peer_group"]], on="npi", how="left", validate="one_to_one"
    )

    # ---------------------------
    # View 2 peer z-scores + Isolation Forest
    # This mirrors the notebook's final View 2 feature set.
    # ---------------------------
    v2_valid_base = (
        v2["total_services"].notna()
        & v2["sum_service_beneficiaries"].notna()
        & v2["total_beneficiary_days"].notna()
        & np.isfinite(v2["total_services"])
        & np.isfinite(v2["sum_service_beneficiaries"])
        & np.isfinite(v2["total_beneficiary_days"])
        & (v2["total_services"] >= 0)
        & (v2["sum_service_beneficiaries"] > 0)
        & (v2["total_beneficiary_days"] >= 0)
        & v2[VIEW2_BASE].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    )
    v2 = v2.loc[v2_valid_base].copy()
    v2_peer_sizes = v2.groupby("peer_group", observed=True)["npi"].nunique().astype(int)
    v2_eligible_peers = v2_peer_sizes[v2_peer_sizes >= config.min_peer_size]
    v2 = v2.loc[v2["peer_group"].isin(v2_eligible_peers.index)].copy()
    if v2.empty:
        raise ValueError("No CMS peer groups have enough valid providers to fit View 2.")

    peer_stats_records: dict[str, tuple[str, str]] = {}
    for feature in VIEW2_BASE:
        peer_stats_records[f"{feature}_mean"] = (feature, "mean")
        peer_stats_records[f"{feature}_std"] = (feature, "std")
    v2_peer_stats = (
        v2.groupby("peer_group", observed=True)
        .agg(peer_size=("npi", "nunique"), **peer_stats_records)
        .reset_index()
    )

    for feature in VIEW2_BASE:
        grouped = v2.groupby("peer_group", observed=True)[feature]
        mean = grouped.transform("mean")
        std = grouped.transform("std")
        z = (v2[feature] - mean) / std
        z = z.mask(std == 0, 0.0)
        v2[f"{feature}_peer_z"] = z

    v2_valid = v2[VIEW2_FEATURES].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
    if not v2_valid.any():
        raise ValueError("No valid CMS providers were available to fit View 2.")
    v2_model = IsolationForest(
        n_estimators=config.n_estimators,
        max_samples="auto",
        contamination="auto",
        random_state=config.random_state,
        n_jobs=-1,
    )
    v2_model.fit(v2.loc[v2_valid, VIEW2_FEATURES])
    v2_raw = -v2_model.decision_function(v2.loc[v2_valid, VIEW2_FEATURES])
    v2_raw_sorted = np.sort(v2_raw.astype(np.float32))
    n_view2_reference_providers = int(len(v2_raw_sorted))

    del v2
    gc.collect()

    # Build provider-level financial aggregates only after View 2 intermediates are freed.
    fin = _build_financial_provider(df).merge(
        provider_meta[["npi", "peer_group"]], on="npi", how="left", validate="one_to_one"
    )

    # ---------------------------
    # View 3 reference ratio distributions
    # ---------------------------
    fin = fin.loc[
        fin["peer_group"].isin(eligible_peers.index)
        & fin["payment_to_charge_ratio"].notna()
        & np.isfinite(fin["payment_to_charge_ratio"]),
        ["npi", "peer_group", "payment_to_charge_ratio"],
    ].copy()
    view3_peer_ratios = {
        str(peer_group): np.sort(group["payment_to_charge_ratio"].to_numpy(dtype=np.float32))
        for peer_group, group in fin.groupby("peer_group", observed=True)
        if len(group) >= config.min_peer_size
    }
    n_view3_reference_providers = int(sum(len(values) for values in view3_peer_ratios.values()))

    dimension_values = {
        "provider_type": sorted(provider_meta["provider_type"].dropna().astype(str).unique().tolist()),
        "entity_type": sorted(provider_meta["entity_type"].dropna().astype(str).unique().tolist()),
        "state": sorted(provider_meta["state"].dropna().astype(str).unique().tolist()),
    }

    metadata = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "reference_id": REFERENCE_ID,
        "name": REFERENCE_NAME,
        "source": source_name,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "minimum_peer_size": config.min_peer_size,
        "peer_dimensions": ["provider_type", "entity_type", "state"],
        "n_reference_rows": int(len(df)),
        "n_reference_providers": int(provider_meta["npi"].nunique()),
        "n_peer_groups": int(peer_sizes.size),
        "n_eligible_peer_groups": int(eligible_peers.size),
        "n_view1_reference_providers": n_view1_reference_providers,
        "n_view2_reference_providers": n_view2_reference_providers,
        "n_view3_reference_providers": n_view3_reference_providers,
        "build_runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "scoring_note": "Scores represent anomaly relative to CMS peers, not probability of fraud.",
    }

    return {
        "metadata": metadata,
        "dimension_values": dimension_values,
        "peer_sizes": {str(k): int(v) for k, v in eligible_peers.items()},
        "view1": {
            "model": v1_model,
            "peer_profile": peer_profile,
            "reference_raw_sorted": v1_raw_sorted,
        },
        "view2": {
            "model": v2_model,
            "peer_stats": v2_peer_stats.reset_index(drop=True),
            "reference_raw_sorted": v2_raw_sorted,
        },
        "view3": {
            "peer_ratios": view3_peer_ratios,
        },
    }
