


from __future__ import annotations

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.config import Settings, load_reference_registry
from app.constants import COLUMN_ALIASES, CORE_FIELDS, VIEW_DEFINITIONS
from app.llm_explainer import explain_provider
from app.pipeline.response import build_provider_records
from app.pipeline.scoring import score_target
from app.reference_store import ReferenceNotReadyError, get_reference_store
from app.utils.data_loader import (
    InputValidationError,
    inspect_target_dataframe,
    load_csv_bytes,
)


settings = Settings()
reference_registry = load_reference_registry(settings)
DEFAULT_REFERENCE_ID = reference_registry["default_reference_id"]


app = FastAPI(
    title="MedSync Provider Risk API",
    version="1.2.0",
    description=(
        "Scores externally submitted provider/service data against a selected "
        "reference population. Providers are compared with matching peers "
        "within that reference using provider type, entity type, and state. "
        "Scores measure peer-relative anomaly, not fraud probability."
    ),
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def require_api_key(
    x_api_key: str | None = Header(default=None),
) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
        )


def get_enabled_reference_ids() -> set[str]:
    return {
        ref["reference_id"]
        for ref in reference_registry["references"]
        if ref.get("enabled", True)
    }


def ensure_reference_exists(reference_id: str) -> None:
    if reference_id not in get_enabled_reference_ids():
        raise HTTPException(
            status_code=404,
            detail=f"Unknown or disabled reference_id: {reference_id}",
        )


def build_peer_coverage(prepared, artifact: dict) -> dict:
    providers = prepared[
        [
            "npi",
            "provider_type",
            "entity_type",
            "state",
            "peer_group",
        ]
    ].drop_duplicates("npi")

    view_peer_sets = {
        "service_billing": set(
            map(str, artifact["peer_sizes"].keys())
        ),
        "service_utilization": set(
            artifact["view2"]["peer_stats"]["peer_group"].astype(str)
        ),
        "financial_payment": set(
            map(str, artifact["view3"]["peer_ratios"].keys())
        ),
    }

    per_view = {}

    for key, eligible_peers in view_peer_sets.items():
        matched = (
            providers["peer_group"]
            .astype(str)
            .isin(eligible_peers)
        )

        per_view[key] = {
            "providers_with_eligible_reference_peer": int(
                matched.sum()
            ),
            "providers_without_eligible_reference_peer": int(
                (~matched).sum()
            ),
            "coverage_rate": (
                round(float(matched.mean()), 6)
                if len(matched)
                else 0.0
            ),
        }

    base_eligible = view_peer_sets["service_billing"]

    unmatched = providers.loc[
        ~providers["peer_group"]
        .astype(str)
        .isin(base_eligible)
    ].copy()

    if unmatched.empty:
        examples = []
    else:
        examples = (
            unmatched.groupby(
                [
                    "provider_type",
                    "entity_type",
                    "state",
                    "peer_group",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="provider_count")
            .sort_values(
                "provider_count",
                ascending=False,
            )
            .head(20)
            .to_dict(orient="records")
        )

    peer_dimensions = artifact.get(
        "metadata",
        {},
    ).get(
        "peer_dimensions",
        ["provider_type", "entity_type", "state"],
    )

    return {
        "provider_count": int(len(providers)),
        "per_view": per_view,
        "unmatched_peer_group_examples": examples,
        "peer_dimensions": peer_dimensions,
        "note": (
            "Target provider values must map to an eligible peer "
            "inside the selected reference population. "
            "External labels may require mapping before scoring."
        ),
    }


async def read_upload(file: UploadFile) -> bytes:
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A CSV file is required.",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024

    content = await file.read(max_bytes + 1)

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Upload exceeds the "
                f"{settings.max_upload_mb} MB limit."
            ),
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    return content


@app.exception_handler(InputValidationError)
def input_validation_handler(
    _,
    exc: InputValidationError,
):
    return JSONResponse(
        status_code=422,
        content={
            "error": "invalid_target_data",
            "message": str(exc),
            "details": exc.details,
        },
    )


@app.exception_handler(ReferenceNotReadyError)
def reference_not_ready_handler(
    _,
    exc: ReferenceNotReadyError,
):
    return JSONResponse(
        status_code=503,
        content={
            "error": "reference_not_ready",
            "message": str(exc),
        },
    )


@app.get("/")
def root() -> dict:
    return {
        "service": "MedSync Provider Risk API",
        "default_reference_id": DEFAULT_REFERENCE_ID,
        "docs": "/docs",
        "health": "/health",
        "schema": "/schema",
        "references": "/references",
    }


@app.get("/schema")
def schema() -> dict:
    return {
        "default_reference_id": DEFAULT_REFERENCE_ID,
        "core_peer_fields": CORE_FIELDS,
        "views": VIEW_DEFINITIONS,
        "column_aliases": COLUMN_ALIASES,
        "requirements": {
            "provider_metadata": (
                "Each NPI must have one provider_type, "
                "entity_type, and state within an upload."
            ),
            "peer_value_mapping": (
                "Peer dimension values must map to values "
                "available in the selected reference."
            ),
            "partial_views": (
                "At least one scoring view must have all "
                "required columns. Missing views remain null "
                "and do not count as zero."
            ),
        },
        "score_interpretation": (
            "Scores are peer-relative anomaly strength on a "
            "0-1 scale, not probability of fraud."
        ),
    }


@app.get("/health")
def health() -> dict:
    try:
        metadata = get_reference_store(
            DEFAULT_REFERENCE_ID
        ).metadata

    except ReferenceNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    return {
        "status": "ok",
        "reference_ready": True,
        "default_reference_id": DEFAULT_REFERENCE_ID,
        "loaded_reference_id": metadata["reference_id"],
        "artifact_schema_version": metadata[
            "artifact_schema_version"
        ],
    }


@app.get("/references")
def list_references() -> dict:
    references = []

    for ref in reference_registry["references"]:
        if not ref.get("enabled", True):
            continue

        reference_id = ref["reference_id"]

        public_definition = {
            key: value
            for key, value in ref.items()
            if key != "artifact_path"
        }

        try:
            artifact = get_reference_store(
                reference_id
            ).load()

            references.append(
                {
                    **public_definition,
                    **artifact["metadata"],
                    "ready": True,
                    "supported_views": [
                        spec["name"]
                        for spec in VIEW_DEFINITIONS.values()
                    ],
                    "dimension_values": artifact.get(
                        "dimension_values",
                        {},
                    ),
                }
            )

        except ReferenceNotReadyError as exc:
            references.append(
                {
                    **public_definition,
                    "ready": False,
                    "error": str(exc),
                }
            )

    return {
        "default_reference_id": DEFAULT_REFERENCE_ID,
        "references": references,
    }


@app.get("/references/{reference_id}")
def get_reference(reference_id: str) -> dict:
    ensure_reference_exists(reference_id)

    artifact = get_reference_store(
        reference_id
    ).load()

    return {
        **artifact["metadata"],
        "supported_views": [
            spec["name"]
            for spec in VIEW_DEFINITIONS.values()
        ],
        "dimension_values": artifact.get(
            "dimension_values",
            {},
        ),
    }


@app.post(
    "/validate",
    dependencies=[Depends(require_api_key)],
)
async def validate_target(
    file: UploadFile = File(...),
    reference_id: str = Query(
        default=DEFAULT_REFERENCE_ID
    ),
) -> dict:

    ensure_reference_exists(reference_id)

    content = await read_upload(file)

    df = await run_in_threadpool(
        load_csv_bytes,
        content,
    )

    prepared, inspection = await run_in_threadpool(
        inspect_target_dataframe,
        df,
    )

    artifact = get_reference_store(
        reference_id
    ).load()

    return {
        "valid": True,
        "filename": file.filename,
        "reference_id": reference_id,
        **inspection,
        "peer_coverage": build_peer_coverage(
            prepared,
            artifact,
        ),
    }


@app.post(
    "/analyze",
    dependencies=[Depends(require_api_key)],
)
async def analyze_target(
    file: UploadFile = File(...),
    reference_id: str = Query(
        default=DEFAULT_REFERENCE_ID
    ),
    limit: int = Query(
        default=100,
        ge=1,
    ),
    include_explanations: bool = Query(
        default=False,
        description=(
            "When true, generate plain-language LLM explanations "
            "for the highest-ranked returned providers."
        ),
    ),
    explanation_limit: int = Query(
        default=3,
        ge=1,
        le=20,
        description=(
            "Maximum number of returned providers to send to the "
            "Hugging Face explanation model."
        ),
    ),
) -> dict:

    ensure_reference_exists(reference_id)

    content = await read_upload(file)

    df = await run_in_threadpool(
        load_csv_bytes,
        content,
    )

    prepared, inspection = await run_in_threadpool(
        inspect_target_dataframe,
        df,
    )

    try:
        artifact = get_reference_store(
            reference_id
        ).load()

    except ReferenceNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    scored = await run_in_threadpool(
        score_target,
        prepared,
        artifact,
    )

    output_limit = min(
        limit,
        settings.max_output_rows,
    )

    results = build_provider_records(
        scored,
        output_limit,
    )

    explanation_requested = min(
        explanation_limit,
        len(results),
    ) if include_explanations else 0

    explanations_generated = 0
    explanation_failures = 0

    if include_explanations:
        for index in range(explanation_requested):
            try:
                explanation = await run_in_threadpool(
                    explain_provider,
                    results[index],
                    artifact["metadata"],
                )

                results[index]["ai_explanation"] = explanation

                if explanation is not None:
                    explanations_generated += 1

            except Exception:
                # LLM failure must never break deterministic MedSync scoring.
                results[index]["ai_explanation"] = None
                explanation_failures += 1

    ranked_count = int(
        scored["overall_risk_score"]
        .notna()
        .sum()
    )

    view_valid_counts = {
        "service_billing": int(
            scored["service_billing_score"]
            .notna()
            .sum()
        ),
        "service_utilization": int(
            scored["service_utilization_score"]
            .notna()
            .sum()
        ),
        "financial_payment": int(
            scored["financial_payment_score"]
            .notna()
            .sum()
        ),
    }

    warnings: list[str] = []

    if inspection["unavailable_views"]:
        warnings.append(
            "Some views were unavailable because their "
            "required columns were not present. Overall "
            "scores use available views only."
        )

    if ranked_count < inspection["provider_count"]:
        warnings.append(
            "Some providers could not be ranked because "
            "no view had both valid values and an eligible "
            "peer group in the selected reference."
        )

    if include_explanations and explanations_generated == 0:
        warnings.append(
            "LLM explanations were requested but none were generated. "
            "Check HF_TOKEN and MEDSYNC_LLM_MODEL."
        )
    elif explanation_failures:
        warnings.append(
            f"{explanation_failures} requested LLM explanation(s) failed. "
            "The deterministic MedSync scores remain valid."
        )

    return {
        "reference": artifact["metadata"],
        "input": {
            "filename": file.filename,
            "reference_id": reference_id,
            **inspection,
            "peer_coverage": build_peer_coverage(
                prepared,
                artifact,
            ),
        },
        "scoring": {
            "n_ranked_providers": ranked_count,
            "view_valid_provider_counts": view_valid_counts,
            "returned_results": len(results),
            "result_limit": output_limit,
            "warnings": warnings,
            "interpretation": (
                "overall_risk_score is peer-relative "
                "anomaly strength on a 0-1 scale, "
                "not probability of fraud."
            ),
        },
        "explanations": {
            "requested": include_explanations,
            "requested_count": explanation_requested,
            "generated_count": explanations_generated,
            "failed_count": explanation_failures,
            "note": (
                "LLM explanations translate existing MedSync evidence into "
                "plain language. They do not calculate or modify risk scores."
            ),
        },
        "results": results,
    }