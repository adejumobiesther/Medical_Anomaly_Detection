from __future__ import annotations

import joblib
from fastapi.testclient import TestClient

from app.pipeline.scoring import score_target
from app.reference_store import get_reference_store


def test_target_scores_all_three_views(artifact, target_df):
    scored = score_target(target_df, artifact)
    assert len(scored) == 1
    row = scored.iloc[0]
    assert row["n_valid_views"] == 3
    assert 0 <= row["overall_risk_score"] <= 1
    assert row["service_billing_score"] >= 0
    assert row["service_utilization_score"] >= 0
    assert row["financial_payment_score"] >= 0
    assert row["peer_group"] == "Cardiology||I||TX"
    assert row["view1_invalid_reason"] is None
    assert row["view2_invalid_reason"] is None
    assert row["view3_invalid_reason"] is None


def test_partial_view_target_is_allowed(artifact, target_df):
    partial = target_df.drop(columns=["avg_submitted_charge", "avg_medicare_payment_amount"])
    scored = score_target(partial, artifact)
    row = scored.iloc[0]
    assert row["n_valid_views"] == 2
    assert row["financial_payment_score"] != row["financial_payment_score"]  # NaN
    assert 0 <= row["overall_risk_score"] <= 1


def test_api_analyze(monkeypatch, tmp_path, artifact, target_df):
    artifact_path = tmp_path / "cms.joblib"
    joblib.dump(artifact, artifact_path)
    monkeypatch.setenv("MEDSYNC_REFERENCE_ARTIFACT", str(artifact_path))
    get_reference_store.cache_clear()

    from app.main import app

    client = TestClient(app)
    csv_bytes = target_df.drop(columns=["peer_group"]).to_csv(index=False).encode()
    response = client.post(
        "/analyze?limit=10",
        files={"file": ("target.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["input"]["peer_coverage"]["per_view"]["service_billing"]["coverage_rate"] == 1.0
    assert payload["scoring"]["n_ranked_providers"] == 1
    assert payload["results"][0]["n_valid_views"] == 3
    assert payload["results"][0]["overall_risk_score"] is not None


def test_api_validate_and_schema(monkeypatch, tmp_path, artifact, target_df):
    artifact_path = tmp_path / "cms.joblib"
    joblib.dump(artifact, artifact_path)
    monkeypatch.setenv("MEDSYNC_REFERENCE_ARTIFACT", str(artifact_path))
    get_reference_store.cache_clear()

    from app.main import app

    client = TestClient(app)
    schema = client.get("/schema")
    assert schema.status_code == 200
    assert "service_billing" in schema.json()["views"]

    csv_bytes = target_df.drop(columns=["peer_group"]).to_csv(index=False).encode()
    response = client.post(
        "/validate",
        files={"file": ("target.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["available_views"] == [
        "service_billing", "service_utilization", "financial_payment"
    ]
    assert payload["peer_coverage"]["per_view"]["service_billing"]["coverage_rate"] == 1.0
