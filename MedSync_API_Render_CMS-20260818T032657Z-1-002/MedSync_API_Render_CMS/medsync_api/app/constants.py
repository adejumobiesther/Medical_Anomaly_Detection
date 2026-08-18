REFERENCE_ID = "cms_medicare_part_b_2024"
REFERENCE_NAME = "CMS Medicare Part B 2024"
ARTIFACT_SCHEMA_VERSION = 3

CORE_FIELDS = ["npi", "provider_type", "entity_type", "state"]

VIEW_DEFINITIONS = {
    "service_billing": {
        "name": "Service Billing Pattern",
        "required_fields": ["hcpcs_code", "total_services"],
    },
    "service_utilization": {
        "name": "Service Utilization Pattern",
        "required_fields": [
            "total_services",
            "total_beneficiaries",
            "total_beneficiary_days",
        ],
    },
    "financial_payment": {
        "name": "Financial Payment Pattern",
        "required_fields": [
            "total_services",
            "avg_submitted_charge",
            "avg_medicare_payment_amount",
        ],
    },
}

REFERENCE_BUILD_FIELDS = CORE_FIELDS + [
    "hcpcs_code",
    "total_services",
    "total_beneficiaries",
    "total_beneficiary_days",
    "avg_submitted_charge",
    "avg_medicare_payment_amount",
]

FULL_REFERENCE_FIELDS = CORE_FIELDS + sorted(
    {field for view in VIEW_DEFINITIONS.values() for field in view["required_fields"]}
) + [
    "avg_medicare_allowed_amount",
    "avg_medicare_standardized_amount",
]

COLUMN_ALIASES = {
    "npi": ["npi", "NPI", "Rndrng_NPI"],
    "provider_type": ["provider_type", "Provider Type", "Rndrng_Prvdr_Type"],
    "entity_type": ["entity_type", "Entity Type", "Rndrng_Prvdr_Ent_Cd"],
    "state": ["state", "State", "Rndrng_Prvdr_State_Abrvtn"],
    "hcpcs_code": ["hcpcs_code", "HCPCS", "HCPCS_Cd"],
    "hcpcs_description": ["hcpcs_description", "HCPCS_Desc"],
    "total_services": ["total_services", "Tot_Srvcs"],
    "total_beneficiaries": ["total_beneficiaries", "Tot_Benes"],
    "total_beneficiary_days": ["total_beneficiary_days", "Tot_Bene_Day_Srvcs"],
    "avg_submitted_charge": ["avg_submitted_charge", "Avg_Sbmtd_Chrg"],
    "avg_medicare_allowed_amount": [
        "avg_medicare_allowed_amount",
        "Avg_Mdcr_Alowd_Amt",
    ],
    "avg_medicare_payment_amount": [
        "avg_medicare_payment_amount",
        "Avg_Mdcr_Pymt_Amt",
    ],
    "avg_medicare_standardized_amount": [
        "avg_medicare_standardized_amount",
        "Avg_Mdcr_Stdzd_Amt",
    ],
    "place_of_service": ["place_of_service", "Place_Of_Srvc"],
    "medicare_participating_indicator": [
        "medicare_participating_indicator",
        "Rndrng_Prvdr_Mdcr_Prtcptg_Ind",
    ],
}

NUMERIC_FIELDS = [
    "total_services",
    "total_beneficiaries",
    "total_beneficiary_days",
    "avg_submitted_charge",
    "avg_medicare_allowed_amount",
    "avg_medicare_payment_amount",
    "avg_medicare_standardized_amount",
]
