"""Generate small one-file reference/target fixtures for local smoke testing only.

Production/reference building uses the real CMS 2024 Provider & Service CSV via
scripts/build_cms_reference.py. This file is intentionally not part of the
production workflow.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
root = Path(__file__).resolve().parent
(root / "data" / "smoke").mkdir(parents=True, exist_ok=True)

rows: list[dict] = []
for i in range(24):
    npi = str(1000000000 + i)
    weights = rng.dirichlet([3.0, 2.0, 1.0])
    for code, weight in zip(["99213", "99214", "93000"], weights):
        services = max(5, int(500 * weight))
        beneficiaries = max(2, int(services * rng.uniform(0.45, 0.8)))
        charge = rng.uniform(80, 180)
        payment = charge * rng.uniform(0.25, 0.45)
        rows.append({
            "Rndrng_NPI": npi,
            "Rndrng_Prvdr_Type": "Cardiology",
            "Rndrng_Prvdr_Ent_Cd": "I",
            "Rndrng_Prvdr_State_Abrvtn": "TX",
            "HCPCS_Cd": code,
            "Tot_Srvcs": services,
            "Tot_Benes": beneficiaries,
            "Tot_Bene_Day_Srvcs": max(1, int(beneficiaries * rng.uniform(1.0, 2.2))),
            "Avg_Sbmtd_Chrg": charge,
            "Avg_Mdcr_Alowd_Amt": charge * 0.5,
            "Avg_Mdcr_Pymt_Amt": payment,
            "Avg_Mdcr_Stdzd_Amt": payment,
        })

reference = pd.DataFrame(rows)
target = pd.DataFrame([
    {
        "npi": "9000000001", "provider_type": "Cardiology", "entity_type": "I", "state": "TX",
        "hcpcs_code": "SPECIAL", "total_services": 900, "total_beneficiaries": 50,
        "total_beneficiary_days": 250, "avg_submitted_charge": 1000,
        "avg_medicare_allowed_amount": 900, "avg_medicare_payment_amount": 850,
        "avg_medicare_standardized_amount": 850,
    },
    {
        "npi": "9000000001", "provider_type": "Cardiology", "entity_type": "I", "state": "TX",
        "hcpcs_code": "99213", "total_services": 20, "total_beneficiaries": 10,
        "total_beneficiary_days": 10, "avg_submitted_charge": 120,
        "avg_medicare_allowed_amount": 60, "avg_medicare_payment_amount": 40,
        "avg_medicare_standardized_amount": 40,
    },
])

reference.to_csv(root / "data" / "smoke" / "cms_reference_smoke.csv", index=False)
target.to_csv(root / "data" / "smoke" / "target_smoke.csv", index=False)
print("Wrote data/smoke/cms_reference_smoke.csv and data/smoke/target_smoke.csv")
