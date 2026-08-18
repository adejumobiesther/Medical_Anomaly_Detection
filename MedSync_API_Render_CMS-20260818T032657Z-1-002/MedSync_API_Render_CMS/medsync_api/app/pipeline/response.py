from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.pipeline.common import clean_finite


def _clean_dict(record: dict[str, Any]) -> dict[str, Any]:
    return {key: clean_finite(value) for key, value in record.items()}


def build_provider_records(scored: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    frame = scored if limit is None else scored.head(limit)
    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        top_codes = row.get("top_unusual_codes")
        if not isinstance(top_codes, list):
            top_codes = []
        records.append({
            "npi": str(row["npi"]),
            "provider_type": row.get("provider_type"),
            "entity_type": row.get("entity_type"),
            "state": row.get("state"),
            "peer_group": row.get("peer_group"),
            "priority_rank": clean_finite(row.get("priority_rank")),
            "overall_risk_score": clean_finite(row.get("overall_risk_score")),
            "n_valid_views": int(row.get("n_valid_views", 0)),
            "service_billing_score": clean_finite(row.get("service_billing_score")),
            "service_utilization_score": clean_finite(row.get("service_utilization_score")),
            "financial_payment_score": clean_finite(row.get("financial_payment_score")),
            "views": {
                "service_billing": {
                    "name": "Service Billing Pattern",
                    "valid": bool(row.get("view1_valid", False)),
                    "invalid_reason": row.get("view1_invalid_reason"),
                    "score": clean_finite(row.get("service_billing_score")),
                    "peer_size": clean_finite(row.get("peer_size")),
                    "js_divergence": clean_finite(row.get("js_divergence")),
                    "zero_peer_code_service_share": clean_finite(row.get("pct_service_volume_in_zero_peer_codes")),
                    "top_unusual_codes": [_clean_dict(item) for item in top_codes],
                },
                "service_utilization": {
                    "name": "Service Utilization Pattern",
                    "valid": bool(row.get("view2_valid", False)),
                    "invalid_reason": row.get("view2_invalid_reason"),
                    "score": clean_finite(row.get("service_utilization_score")),
                    "peer_size": clean_finite(row.get("view2_peer_size")),
                    "total_services": clean_finite(row.get("total_services")),
                    "sum_service_beneficiaries": clean_finite(row.get("sum_service_beneficiaries")),
                    "total_beneficiary_days": clean_finite(row.get("total_beneficiary_days")),
                    "services_per_summed_beneficiary": clean_finite(row.get("services_per_summed_beneficiary")),
                    "beneficiary_days_per_summed_beneficiary": clean_finite(row.get("beneficiary_days_per_summed_beneficiary")),
                    "peer_z_scores": {
                        "log_total_services": clean_finite(row.get("log_total_services_peer_z")),
                        "log_services_per_summed_beneficiary": clean_finite(row.get("log_services_per_summed_beneficiary_peer_z")),
                        "log_beneficiary_days_per_summed_beneficiary": clean_finite(row.get("log_beneficiary_days_per_summed_beneficiary_peer_z")),
                    },
                },
                "financial_payment": {
                    "name": "Financial Payment Pattern",
                    "valid": bool(row.get("view3_valid", False)),
                    "invalid_reason": row.get("view3_invalid_reason"),
                    "score": clean_finite(row.get("financial_payment_score")),
                    "peer_size": clean_finite(row.get("view3_peer_size")),
                    "payment_to_charge_ratio": clean_finite(row.get("payment_to_charge_ratio")),
                    "allowed_to_charge_ratio": clean_finite(row.get("allowed_to_charge_ratio")),
                    "payment_to_charge_peer_percentile": clean_finite(row.get("payment_to_charge_peer_percentile")),
                },
            },
        })
    return records
