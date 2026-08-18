from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.constants import VIEW_DEFINITIONS
from app.pipeline.common import empirical_percentile, provider_all_rows_valid
from app.pipeline.reference_builder import VIEW1_FEATURES, VIEW2_BASE, VIEW2_FEATURES


def _base_provider_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[["npi", "provider_type", "entity_type", "state", "peer_group"]].drop_duplicates("npi")


def _dataset_view_available(df: pd.DataFrame, key: str) -> tuple[bool, list[str]]:
    required = VIEW_DEFINITIONS[key]["required_fields"]
    missing = [field for field in required if field not in df.columns]
    return not missing, missing


def score_service_billing(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    columns = [
        "npi", "peer_group", "peer_size", "view1_valid", "view1_invalid_reason",
        "js_divergence", "pct_service_volume_in_zero_peer_codes",
        "view1_anomaly_raw", "service_billing_score", "top_unusual_codes",
    ]
    available, missing = _dataset_view_available(df, "service_billing")
    if not available:
        out = _base_provider_frame(df)[["npi"]].copy()
        out["view1_valid"] = False
        out["view1_invalid_reason"] = "missing_columns:" + ",".join(missing)
        for col in columns:
            if col not in out:
                out[col] = np.nan if col not in {"view1_valid", "view1_invalid_reason", "top_unusual_codes"} else out.get(col)
        out["top_unusual_codes"] = [[] for _ in range(len(out))]
        return out[columns]

    work = df[["npi", "peer_group", "hcpcs_code", "total_services"]].copy()
    row_valid = (
        work["hcpcs_code"].notna()
        & work["total_services"].notna()
        & np.isfinite(work["total_services"])
        & (work["total_services"] >= 0)
    )
    provider_valid_rows = provider_all_rows_valid(work, row_valid)
    valid_provider_ids = set(work.loc[provider_valid_rows, "npi"])
    work = work[work["npi"].isin(valid_provider_ids)].copy()

    profile = (
        work.groupby(["npi", "peer_group", "hcpcs_code"], as_index=False, observed=True)["total_services"]
        .sum()
    )
    totals = profile.groupby("npi", observed=True)["total_services"].transform("sum")
    positive_provider = totals > 0
    profile = profile.loc[positive_provider].copy()
    totals = profile.groupby("npi", observed=True)["total_services"].transform("sum")
    profile["p"] = profile["total_services"] / totals

    peer_profile = artifact["view1"]["peer_profile"]
    merged = profile.copy()
    lookup_keys = pd.MultiIndex.from_frame(merged[["peer_group", "hcpcs_code"]])
    merged["q"] = peer_profile.reindex(lookup_keys).to_numpy(dtype=float)
    merged["q"] = merged["q"].fillna(0.0)
    p = merged["p"].to_numpy(dtype=float)
    q = merged["q"].to_numpy(dtype=float)
    m = (p + q) / 2.0
    p_term = np.zeros_like(p)
    q_term = np.zeros_like(q)
    mask_p = p > 0
    mask_q = q > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        p_term[mask_p] = p[mask_p] * np.log2(p[mask_p] / m[mask_p])
        q_term[mask_q] = q[mask_q] * np.log2(q[mask_q] / m[mask_q])
    merged["js_used"] = 0.5 * (p_term + q_term)
    merged["zero_peer_volume"] = np.where(q <= 1e-12, p, 0.0)
    merged["abs_mix_gap"] = np.abs(p - q)

    scored = (
        merged.groupby(["npi", "peer_group"], as_index=False, observed=True)
        .agg(
            js_used=("js_used", "sum"),
            q_on_provider_codes=("q", "sum"),
            pct_service_volume_in_zero_peer_codes=("zero_peer_volume", "sum"),
        )
    )
    scored["js_divergence"] = scored["js_used"] + 0.5 * np.clip(
        1.0 - scored["q_on_provider_codes"], 0.0, 1.0
    )
    scored["peer_size"] = scored["peer_group"].map(artifact["peer_sizes"])
    eligible = scored["peer_size"].notna()
    scored["view1_valid"] = eligible
    scored["view1_invalid_reason"] = np.where(eligible, None, "no_eligible_reference_peer_group")
    scored["view1_anomaly_raw"] = np.nan
    scored["service_billing_score"] = np.nan
    if eligible.any():
        model = artifact["view1"]["model"]
        X = scored.loc[eligible, VIEW1_FEATURES]
        raw = -model.decision_function(X)
        scored.loc[eligible, "view1_anomaly_raw"] = raw
        scored.loc[eligible, "service_billing_score"] = empirical_percentile(
            raw, artifact["view1"]["reference_raw_sorted"]
        )

    top_codes = {}
    for npi, group in merged.sort_values(["npi", "abs_mix_gap"], ascending=[True, False]).groupby("npi", observed=True):
        top_codes[npi] = [
            {
                "hcpcs_code": str(row.hcpcs_code),
                "target_service_share": float(row.p),
                "cms_peer_service_share": float(row.q),
            }
            for row in group.head(5).itertuples()
        ]
    scored["top_unusual_codes"] = scored["npi"].map(top_codes).apply(lambda x: x if isinstance(x, list) else [])

    base = _base_provider_frame(df)[["npi"]]
    out = base.merge(scored, on="npi", how="left")
    invalid_source = ~out["npi"].isin(valid_provider_ids)
    out.loc[invalid_source, "view1_valid"] = False
    out.loc[invalid_source, "view1_invalid_reason"] = "invalid_or_missing_billing_values"
    out["view1_valid"] = out["view1_valid"].fillna(False)
    missing_reason = (~out["view1_valid"]) & out["view1_invalid_reason"].isna()
    out.loc[missing_reason, "view1_invalid_reason"] = "no_positive_service_volume"
    out.loc[out["view1_valid"], "view1_invalid_reason"] = None
    out["top_unusual_codes"] = out["top_unusual_codes"].apply(lambda x: x if isinstance(x, list) else [])
    return out[columns]


def score_service_utilization(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    columns = [
        "npi", "view2_valid", "view2_invalid_reason", "view2_peer_size",
        "total_services", "sum_service_beneficiaries", "total_beneficiary_days",
        "services_per_summed_beneficiary", "beneficiary_days_per_summed_beneficiary",
        *VIEW2_FEATURES, "view2_anomaly_raw", "service_utilization_score",
    ]
    available, missing = _dataset_view_available(df, "service_utilization")
    base = _base_provider_frame(df)[["npi"]].copy()
    if not available:
        base["view2_valid"] = False
        base["view2_invalid_reason"] = "missing_columns:" + ",".join(missing)
        for col in columns:
            if col not in base:
                base[col] = np.nan
        return base[columns]

    work = df[["npi", "peer_group", "total_services", "total_beneficiaries", "total_beneficiary_days"]].copy()
    row_valid = pd.Series(True, index=work.index)
    for column in ["total_services", "total_beneficiaries", "total_beneficiary_days"]:
        row_valid &= work[column].notna() & np.isfinite(work[column]) & (work[column] >= 0)
    provider_valid_rows = provider_all_rows_valid(work, row_valid)
    valid_provider_ids = set(work.loc[provider_valid_rows, "npi"])

    agg = (
        work[work["npi"].isin(valid_provider_ids)]
        .groupby(["npi", "peer_group"], as_index=False, observed=True)
        .agg(
            total_services=("total_services", "sum"),
            sum_service_beneficiaries=("total_beneficiaries", "sum"),
            total_beneficiary_days=("total_beneficiary_days", "sum"),
        )
    )
    agg["services_per_summed_beneficiary"] = agg["total_services"] / agg["sum_service_beneficiaries"]
    agg["beneficiary_days_per_summed_beneficiary"] = agg["total_beneficiary_days"] / agg["sum_service_beneficiaries"]
    agg["log_total_services"] = np.log1p(agg["total_services"])
    agg["log_services_per_summed_beneficiary"] = np.log1p(agg["services_per_summed_beneficiary"])
    agg["log_beneficiary_days_per_summed_beneficiary"] = np.log1p(agg["beneficiary_days_per_summed_beneficiary"])

    peer_stats = artifact["view2"]["peer_stats"].rename(columns={"peer_size": "view2_peer_size"})
    agg = agg.merge(peer_stats, on="peer_group", how="left", validate="many_to_one")
    zero_variance_difference = pd.Series(False, index=agg.index)
    for feature in VIEW2_BASE:
        mean_col = f"{feature}_mean"
        std_col = f"{feature}_std"
        z_col = f"{feature}_peer_z"
        std = agg[std_col]
        diff = agg[feature] - agg[mean_col]
        normal = std.notna() & np.isfinite(std) & (std > 0)
        agg[z_col] = np.nan
        agg.loc[normal, z_col] = diff[normal] / std[normal]
        zero_same = std.notna() & (std == 0) & np.isclose(diff, 0.0, atol=1e-12)
        agg.loc[zero_same, z_col] = 0.0
        zero_variance_difference |= std.notna() & (std == 0) & ~np.isclose(diff, 0.0, atol=1e-12)

    score_valid = (
        agg["view2_peer_size"].notna()
        & agg[VIEW2_FEATURES].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        & ~zero_variance_difference
    )
    agg["view2_valid"] = score_valid
    agg["view2_invalid_reason"] = None
    agg.loc[agg["view2_peer_size"].isna(), "view2_invalid_reason"] = "no_eligible_reference_peer_group"
    agg.loc[zero_variance_difference, "view2_invalid_reason"] = "zero_reference_variance_for_different_target_value"
    agg.loc[agg["sum_service_beneficiaries"] <= 0, "view2_invalid_reason"] = "nonpositive_summed_beneficiary_count"
    agg.loc[agg["sum_service_beneficiaries"] <= 0, "view2_valid"] = False
    agg["view2_anomaly_raw"] = np.nan
    agg["service_utilization_score"] = np.nan
    if agg["view2_valid"].any():
        X = agg.loc[agg["view2_valid"], VIEW2_FEATURES]
        raw = -artifact["view2"]["model"].decision_function(X)
        agg.loc[agg["view2_valid"], "view2_anomaly_raw"] = raw
        agg.loc[agg["view2_valid"], "service_utilization_score"] = empirical_percentile(
            raw, artifact["view2"]["reference_raw_sorted"]
        )

    out = base.merge(agg, on="npi", how="left")
    invalid_source = ~out["npi"].isin(valid_provider_ids)
    out.loc[invalid_source, "view2_valid"] = False
    out.loc[invalid_source, "view2_invalid_reason"] = "invalid_or_missing_utilization_values"
    out["view2_valid"] = out["view2_valid"].fillna(False)
    missing_reason = (~out["view2_valid"]) & out["view2_invalid_reason"].isna()
    out.loc[missing_reason, "view2_invalid_reason"] = "utilization_not_scoreable"
    out.loc[out["view2_valid"], "view2_invalid_reason"] = None
    return out[columns]


def score_financial_payment(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    columns = [
        "npi", "view3_valid", "view3_invalid_reason", "view3_peer_size",
        "payment_to_charge_ratio", "allowed_to_charge_ratio",
        "payment_to_charge_peer_percentile", "financial_payment_score",
    ]
    available, missing = _dataset_view_available(df, "financial_payment")
    base = _base_provider_frame(df)[["npi"]].copy()
    if not available:
        base["view3_valid"] = False
        base["view3_invalid_reason"] = "missing_columns:" + ",".join(missing)
        for col in columns:
            if col not in base:
                base[col] = np.nan
        return base[columns]

    cols = ["npi", "peer_group", "total_services", "avg_submitted_charge", "avg_medicare_payment_amount"]
    has_allowed = "avg_medicare_allowed_amount" in df.columns
    if has_allowed:
        cols.append("avg_medicare_allowed_amount")
    work = df[cols].copy()
    row_valid = (
        work["total_services"].notna() & np.isfinite(work["total_services"]) & (work["total_services"] >= 0)
        & work["avg_submitted_charge"].notna() & np.isfinite(work["avg_submitted_charge"]) & (work["avg_submitted_charge"] >= 0)
        & work["avg_medicare_payment_amount"].notna() & np.isfinite(work["avg_medicare_payment_amount"]) & (work["avg_medicare_payment_amount"] >= 0)
    )
    provider_valid_rows = provider_all_rows_valid(work, row_valid)
    valid_provider_ids = set(work.loc[provider_valid_rows, "npi"])
    work = work[work["npi"].isin(valid_provider_ids)].copy()
    work["submitted_total"] = work["avg_submitted_charge"] * work["total_services"]
    work["payment_total"] = work["avg_medicare_payment_amount"] * work["total_services"]
    if has_allowed:
        work["allowed_total"] = work["avg_medicare_allowed_amount"] * work["total_services"]

    agg_spec = {
        "total_submitted_charge": ("submitted_total", "sum"),
        "total_medicare_payment": ("payment_total", "sum"),
    }
    if has_allowed:
        agg_spec["total_allowed_amount"] = ("allowed_total", "sum")
    fin = work.groupby(["npi", "peer_group"], as_index=False, observed=True).agg(**agg_spec)
    fin["payment_to_charge_ratio"] = fin["total_medicare_payment"] / fin["total_submitted_charge"]
    if has_allowed:
        fin["allowed_to_charge_ratio"] = fin["total_allowed_amount"] / fin["total_submitted_charge"]
    else:
        fin["allowed_to_charge_ratio"] = np.nan

    peer_ratios = artifact["view3"]["peer_ratios"]
    rows: list[dict[str, Any]] = []
    for row in fin.itertuples():
        ratios = peer_ratios.get(str(row.peer_group))
        reason = None
        valid = True
        percentile = np.nan
        score = np.nan
        peer_size = 0 if ratios is None else int(len(ratios))
        if row.total_submitted_charge <= 0 or not np.isfinite(row.payment_to_charge_ratio):
            valid = False
            reason = "nonpositive_or_invalid_submitted_charge_total"
        elif ratios is None or len(ratios) == 0:
            valid = False
            reason = "no_eligible_reference_peer_group"
        else:
            x = float(row.payment_to_charge_ratio)
            left = int(np.searchsorted(ratios, x, side="left"))
            right = int(np.searchsorted(ratios, x, side="right"))
            percentile = (left + 0.5 * (right - left) + 0.5) / (len(ratios) + 1)
            score = 2.0 * abs(percentile - 0.5)
        rows.append({
            "npi": row.npi,
            "view3_valid": valid,
            "view3_invalid_reason": reason,
            "view3_peer_size": peer_size,
            "payment_to_charge_ratio": row.payment_to_charge_ratio,
            "allowed_to_charge_ratio": row.allowed_to_charge_ratio,
            "payment_to_charge_peer_percentile": percentile,
            "financial_payment_score": score,
        })

    scored = pd.DataFrame(rows, columns=columns)
    out = base.merge(scored, on="npi", how="left")
    invalid_source = ~out["npi"].isin(valid_provider_ids)
    out.loc[invalid_source, "view3_valid"] = False
    out.loc[invalid_source, "view3_invalid_reason"] = "invalid_or_missing_financial_values"
    out["view3_valid"] = out["view3_valid"].fillna(False)
    missing_reason = (~out["view3_valid"]) & out["view3_invalid_reason"].isna()
    out.loc[missing_reason, "view3_invalid_reason"] = "financial_view_not_scoreable"
    out.loc[out["view3_valid"], "view3_invalid_reason"] = None
    return out[columns]


def score_target(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    base = _base_provider_frame(df)
    v1 = score_service_billing(df, artifact)
    v2 = score_service_utilization(df, artifact)
    v3 = score_financial_payment(df, artifact)

    out = base.merge(v1.drop(columns=["peer_group"]), on="npi", how="left")
    out = out.merge(v2, on="npi", how="left")
    out = out.merge(v3, on="npi", how="left")
    score_cols = ["service_billing_score", "service_utilization_score", "financial_payment_score"]
    out["n_valid_views"] = out[score_cols].notna().sum(axis=1)
    out["overall_risk_score"] = out[score_cols].mean(axis=1, skipna=True)
    out.loc[out["n_valid_views"] == 0, "overall_risk_score"] = np.nan
    out = out.sort_values(["overall_risk_score", "npi"], ascending=[False, True], na_position="last").reset_index(drop=True)
    out["priority_rank"] = np.nan
    ranked = out["overall_risk_score"].notna()
    out.loc[ranked, "priority_rank"] = np.arange(1, int(ranked.sum()) + 1)
    return out
