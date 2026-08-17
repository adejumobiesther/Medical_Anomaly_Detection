from __future__ import annotations

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.constants import COLUMN_ALIASES, CORE_FIELDS, REFERENCE_ID, VIEW_DEFINITIONS
from app.pipeline.response import build_provider_records
from app.pipeline.scoring import score_target
from app.reference_store import ReferenceNotReadyError, get_reference_store
from app.utils.data_loader import InputValidationError, inspect_target_dataframe, load_csv_bytes

settings = Settings()
app = FastAPI(
    title="MedSync Provider Risk API",
    version="1.0.0",
    description=(
        "Scores externally submitted provider/service data against a prebuilt "
        "CMS Medicare Part B 2024 reference. Scores measure peer-relative anomaly, not fraud probability."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")




def build_peer_coverage(prepared, artifact: dict) -> dict:
    providers = prepared[["npi", "provider_type", "entity_type", "state", "peer_group"]].drop_duplicates("npi")

    view_peer_sets = {
        "service_billing": set(map(str, artifact["peer_sizes"].keys())),
        "service_utilization": set(artifact["view2"]["peer_stats"]["peer_group"].astype(str)),
        "financial_payment": set(map(str, artifact["view3"]["peer_ratios"].keys())),
    }
    per_view = {}
    for key, eligible_peers in view_peer_sets.items():
        matched = providers["peer_group"].astype(str).isin(eligible_peers)
        per_view[key] = {
            "providers_with_eligible_reference_peer": int(matched.sum()),
            "providers_without_eligible_reference_peer": int((~matched).sum()),
            "coverage_rate": round(float(matched.mean()), 6) if len(matched) else 0.0,
        }

    base_eligible = view_peer_sets["service_billing"]
    unmatched = providers.loc[~providers["peer_group"].astype(str).isin(base_eligible)].copy()
    if unmatched.empty:
        examples = []
    else:
        examples = (
            unmatched.groupby(["provider_type", "entity_type", "state", "peer_group"], dropna=False)
            .size()
            .reset_index(name="provider_count")
            .sort_values("provider_count", ascending=False)
            .head(20)
            .to_dict(orient="records")
        )
    return {
        "provider_count": int(len(providers)),
        "per_view": per_view,
        "unmatched_peer_group_examples": examples,
        "note": (
            "provider_type, entity_type, and state values must map to an eligible CMS reference peer. "
            "External specialty labels may need to be mapped to CMS provider_type values before scoring."
        ),
    }


async def read_upload(file: UploadFile) -> bytes:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A CSV file is required.")
    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds the {settings.max_upload_mb} MB limit.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    return content


@app.exception_handler(InputValidationError)
def input_validation_handler(_, exc: InputValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "invalid_target_data", "message": str(exc), "details": exc.details},
    )


@app.exception_handler(ReferenceNotReadyError)
def reference_not_ready_handler(_, exc: ReferenceNotReadyError):
    return JSONResponse(
        status_code=503,
        content={"error": "reference_not_ready", "message": str(exc)},
    )


@app.get("/")
def root() -> dict:
    return {
        "service": "MedSync Provider Risk API",
        "reference": REFERENCE_ID,
        "docs": "/docs",
        "health": "/health",
        "schema": "/schema",
    }




@app.get("/schema")
def schema() -> dict:
    return {
        "reference_id": REFERENCE_ID,
        "core_peer_fields": CORE_FIELDS,
        "views": VIEW_DEFINITIONS,
        "column_aliases": COLUMN_ALIASES,
        "requirements": {
            "provider_metadata": "Each NPI must have one provider_type, entity_type, and state within an upload.",
            "peer_value_mapping": "provider_type/entity_type/state values must map to CMS reference values to receive a score.",
            "partial_views": "At least one scoring view must have all required columns; missing views remain null and do not count as zero.",
        },
        "score_interpretation": "Scores are peer-relative anomaly strength on a 0-1 scale, not probability of fraud.",
    }


@app.get("/health")
def health() -> dict:
    try:
        metadata = get_reference_store().metadata
    except ReferenceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "status": "ok",
        "reference_ready": True,
        "reference_id": metadata["reference_id"],
        "artifact_schema_version": metadata["artifact_schema_version"],
    }


@app.get("/references")
def list_references() -> dict:
    store = get_reference_store()
    artifact = store.load()
    metadata = artifact["metadata"]
    return {
        "references": [
            {
                **metadata,
                "supported_views": [spec["name"] for spec in VIEW_DEFINITIONS.values()],
                "dimension_values": artifact.get("dimension_values", {}),
            }
        ]
    }


@app.get("/references/{reference_id}")
def get_reference(reference_id: str) -> dict:
    if reference_id != REFERENCE_ID:
        raise HTTPException(status_code=404, detail="Unknown reference_id.")
    artifact = get_reference_store().load()
    return {**artifact["metadata"], "dimension_values": artifact.get("dimension_values", {})}


@app.post("/validate", dependencies=[Depends(require_api_key)])
async def validate_target(file: UploadFile = File(...)) -> dict:
    content = await read_upload(file)
    df = await run_in_threadpool(load_csv_bytes, content)
    prepared, inspection = await run_in_threadpool(inspect_target_dataframe, df)
    artifact = get_reference_store().load()
    return {
        "valid": True,
        "filename": file.filename,
        "reference_id": REFERENCE_ID,
        **inspection,
        "peer_coverage": build_peer_coverage(prepared, artifact),
    }


@app.post("/analyze", dependencies=[Depends(require_api_key)])
async def analyze_target(
    file: UploadFile = File(...),
    reference_id: str = Query(default=REFERENCE_ID),
    limit: int = Query(default=100, ge=1),
) -> dict:
    if reference_id != REFERENCE_ID:
        raise HTTPException(status_code=404, detail="Unknown reference_id.")
    content = await read_upload(file)
    df = await run_in_threadpool(load_csv_bytes, content)
    prepared, inspection = await run_in_threadpool(inspect_target_dataframe, df)

    try:
        artifact = get_reference_store().load()
    except ReferenceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    scored = await run_in_threadpool(score_target, prepared, artifact)
    output_limit = min(limit, settings.max_output_rows)
    results = build_provider_records(scored, output_limit)
    ranked_count = int(scored["overall_risk_score"].notna().sum())

    view_valid_counts = {
        "service_billing": int(scored["service_billing_score"].notna().sum()),
        "service_utilization": int(scored["service_utilization_score"].notna().sum()),
        "financial_payment": int(scored["financial_payment_score"].notna().sum()),
    }
    warnings: list[str] = []
    if inspection["unavailable_views"]:
        warnings.append(
            "Some views were unavailable because their required columns were not present; overall scores use available views only."
        )
    if ranked_count < inspection["provider_count"]:
        warnings.append(
            "Some providers could not be ranked because no view had both valid values and an eligible CMS peer group."
        )

    return {
        "reference": artifact["metadata"],
        "input": {
            "filename": file.filename,
            **inspection,
            "peer_coverage": build_peer_coverage(prepared, artifact),
        },
        "scoring": {
            "n_ranked_providers": ranked_count,
            "view_valid_provider_counts": view_valid_counts,
            "returned_results": len(results),
            "result_limit": output_limit,
            "warnings": warnings,
            "interpretation": "overall_risk_score is peer-relative anomaly strength on a 0-1 scale, not probability of fraud.",
        },
        "results": results,
    }
