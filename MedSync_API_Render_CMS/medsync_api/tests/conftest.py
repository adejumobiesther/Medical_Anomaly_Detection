from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.pipeline.reference_builder import build_reference_artifact
from app.utils.data_loader import inspect_target_dataframe, normalize_dataframe


@pytest.fixture(scope="session")
def reference_df():
    rng = np.random.default_rng(123)
    rows = []
    for i in range(20):
        npi = str(1000000000 + i)
        weights = rng.dirichlet([4.0, 3.0, 2.0])
        for code, weight in zip(["A", "B", "C"], weights):
            services = max(2, int(400 * weight))
            benes = max(1, int(services * rng.uniform(0.4, 0.8)))
            charge = float(rng.uniform(100, 200))
            payment = charge * float(rng.uniform(0.25, 0.45))
            rows.append({
                "Rndrng_NPI": npi,
                "Rndrng_Prvdr_Type": "Cardiology",
                "Rndrng_Prvdr_Ent_Cd": "I",
                "Rndrng_Prvdr_State_Abrvtn": "TX",
                "HCPCS_Cd": code,
                "Tot_Srvcs": services,
                "Tot_Benes": benes,
                "Tot_Bene_Day_Srvcs": max(1, int(benes * rng.uniform(1.0, 2.2))),
                "Avg_Sbmtd_Chrg": charge,
                "Avg_Mdcr_Alowd_Amt": charge * 0.5,
                "Avg_Mdcr_Pymt_Amt": payment,
                "Avg_Mdcr_Stdzd_Amt": payment,
            })
    return normalize_dataframe(pd.DataFrame(rows))


@pytest.fixture(scope="session")
def artifact(reference_df):
    return build_reference_artifact(reference_df)


@pytest.fixture
def target_df():
    raw = pd.DataFrame([
        {
            "npi": "9000000001", "provider_type": "Cardiology", "entity_type": "I", "state": "TX",
            "hcpcs_code": "SPECIAL", "total_services": 900, "total_beneficiaries": 50,
            "total_beneficiary_days": 250, "avg_submitted_charge": 1000,
            "avg_medicare_allowed_amount": 900, "avg_medicare_payment_amount": 850,
            "avg_medicare_standardized_amount": 850,
        },
        {
            "npi": "9000000001", "provider_type": "Cardiology", "entity_type": "I", "state": "TX",
            "hcpcs_code": "A", "total_services": 20, "total_beneficiaries": 10,
            "total_beneficiary_days": 10, "avg_submitted_charge": 120,
            "avg_medicare_allowed_amount": 60, "avg_medicare_payment_amount": 40,
            "avg_medicare_standardized_amount": 40,
        },
    ])
    prepared, _ = inspect_target_dataframe(normalize_dataframe(raw))
    return prepared
