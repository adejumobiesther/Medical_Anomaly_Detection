# MedSync Provider Risk API

MedSync scores **new provider/service data uploaded by a user** against a **prebuilt CMS Medicare Part B 2024 reference**. The user's target providers are not assumed to be present in the CMS reference.

```text
CMS 2024 Provider & Service CSV (one file)
        |
        | one-time reference build in Colab / data-build environment
        v
cms_medicare_part_b_2024.joblib
        |
        | loaded once by FastAPI on Render
        v
User uploads one target CSV
        |
        +--> Service Billing Pattern
        +--> Service Utilization Pattern
        +--> Financial Payment Pattern
        |
        v
overall_risk_score = mean(available view scores)
```

`overall_risk_score` is **peer-relative anomaly strength**, not the probability that a provider committed fraud.

## What this version changes

The old prototype expected four CSVs (reference providers/services + target providers/services). That architecture is removed.

- **Reference:** one real CMS 2024 Provider & Service CSV, processed once.
- **Target:** one external provider/service CSV uploaded by the user.
- Provider-level and service-level tables are derived internally.
- The deployed API does **not** retrain the CMS models for each user request.
- Missing views are allowed; they remain null and do not count as zero.
- `/validate` checks whether external provider specialty/entity/state values actually map to eligible CMS peer groups before analysis.

## Notebook logic carried into production

Peer groups use:

- provider type / specialty
- entity type
- state
- minimum peer size of 10 providers

### 1. Service Billing Pattern

- provider HCPCS service distribution
- leave-one-out CMS peer distribution during reference calibration
- Jensen-Shannon divergence
- service share on HCPCS codes absent from the provider's CMS peers
- Isolation Forest, 300 trees, random seed 42
- external target raw anomaly score calibrated to the CMS View 1 anomaly-score distribution

### 2. Service Utilization Pattern

Provider-level features:

- `log1p(total_services)`
- `log1p(total_services / summed_service_beneficiaries)`
- `log1p(total_beneficiary_days / summed_service_beneficiaries)`

These are converted to CMS peer-relative z-scores and passed to a 300-tree Isolation Forest. The target anomaly score is calibrated to the CMS View 2 anomaly-score distribution.

### 3. Financial Payment Pattern

- service-weighted payment-to-submitted-charge ratio
- empirical percentile within the target provider's CMS peer group
- financial extremeness = `2 * abs(percentile - 0.5)`

### Final score

```text
n_valid_views = count(non-null view scores)
overall_risk_score = mean(non-null view scores)
```

A missing/invalid view is not interpreted as normal behavior.

## Target CSV format

The API accepts the original CMS column names or canonical MedSync names.

Always required for CMS peer mapping:

```text
npi
provider_type
entity_type
state
```

**Important:** an external `provider_type`, `entity_type`, and `state` must map to values represented in the CMS reference. An external organization may call a specialty something different from CMS. `/validate` reports peer coverage and unmatched peer-group examples so the frontend can request or perform a specialty mapping before scoring.

### Service Billing Pattern

```text
hcpcs_code
total_services
```

### Service Utilization Pattern

```text
total_services
total_beneficiaries
total_beneficiary_days
```

### Financial Payment Pattern

```text
total_services
avg_submitted_charge
avg_medicare_payment_amount
```

Optional evidence:

```text
avg_medicare_allowed_amount
avg_medicare_standardized_amount
```

A header template is in `examples/target_template.csv`.

### CMS aliases recognized automatically

```text
Rndrng_NPI                     -> npi
Rndrng_Prvdr_Type              -> provider_type
Rndrng_Prvdr_Ent_Cd            -> entity_type
Rndrng_Prvdr_State_Abrvtn      -> state
HCPCS_Cd                       -> hcpcs_code
Tot_Srvcs                      -> total_services
Tot_Benes                      -> total_beneficiaries
Tot_Bene_Day_Srvcs             -> total_beneficiary_days
Avg_Sbmtd_Chrg                 -> avg_submitted_charge
Avg_Mdcr_Alowd_Amt             -> avg_medicare_allowed_amount
Avg_Mdcr_Pymt_Amt              -> avg_medicare_payment_amount
Avg_Mdcr_Stdzd_Amt             -> avg_medicare_standardized_amount
```

## Build the real CMS reference in Colab

Do this once whenever the CMS reference or scoring definition changes.

```bash
pip install -r requirements.txt

python scripts/build_cms_reference.py \
  --cms-csv "/content/your_actual_cms_2024_provider_service.csv" \
  --output "/content/cms_medicare_part_b_2024.joblib"
```

The builder:

- reads only the CMS columns needed by the model (not all 28 source columns),
- uses categorical dtypes for repeated low-cardinality CMS dimensions,
- builds views sequentially to reduce peak memory,
- uses a vectorized View 1 calculation instead of a giant dense provider x HCPCS matrix,
- fits the two Isolation Forests,
- creates the financial peer distributions,
- embeds reference dimension values and model metadata,
- prints the artifact SHA256 for deployment verification.

Do **not** put the raw 9.8M-row CMS CSV in the Render web-service repository. Build the artifact outside Render and host the resulting `.joblib` file in an HTTPS-accessible object store.

## Local CLI scoring

```bash
python main.py \
  --target-data /path/to/user_target.csv \
  --reference-artifact artifacts/cms_medicare_part_b_2024.joblib \
  --output outputs/results.json
```

## Local API

```bash
export MEDSYNC_REFERENCE_ARTIFACT=/absolute/path/cms_medicare_part_b_2024.joblib
uvicorn app.main:app --reload
```

Endpoints:

- `GET /health`
- `GET /schema`
- `GET /references`
- `GET /references/cms_medicare_part_b_2024`
- `POST /validate`
- `POST /analyze`
- `GET /docs` for Swagger

Validate a target first:

```bash
curl -X POST http://localhost:8000/validate \
  -F "file=@target.csv"
```

`/validate` returns column/view availability plus CMS peer coverage per view and examples of unmatched peer groups.

Analyze:

```bash
curl -X POST "http://localhost:8000/analyze?limit=100" \
  -F "file=@target.csv"
```

If `MEDSYNC_API_KEY` is set, add:

```text
X-API-Key: your-secret
```

The API processes target uploads in memory; this implementation does not save the user's uploaded CSV to disk.

## Partial-view behavior

If a target has enough fields for two views but not the third, `/analyze` still scores the available views.

```text
Service Billing Pattern       0.93
Service Utilization Pattern   0.87
Financial Payment Pattern     null
n_valid_views                 2
overall_risk_score            0.90
```

A provider can also fail an individual view because it has invalid values or no eligible CMS peer group. The response returns a reason for each invalid view.

## Render deployment

This repository includes `render.yaml` and `DEPLOY_RENDER.md`.

The Render start command is:

```text
python scripts/bootstrap_reference.py && uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

At startup, `bootstrap_reference.py`:

1. uses the artifact already at `MEDSYNC_REFERENCE_ARTIFACT`, or
2. downloads it from `MEDSYNC_REFERENCE_URL`, and
3. optionally verifies it against `MEDSYNC_REFERENCE_SHA256` before starting FastAPI.

Set these environment variables in Render:

```text
MEDSYNC_REFERENCE_URL      stable HTTPS URL to cms_medicare_part_b_2024.joblib
MEDSYNC_REFERENCE_SHA256   checksum printed by build_cms_reference.py
MEDSYNC_API_KEY            secret for /validate and /analyze
MEDSYNC_CORS_ORIGINS       deployed frontend origin(s), comma-separated
```

The Blueprint pins Python `3.13.5` and dependency versions so the scikit-learn models are loaded with the same runtime versions used to build/test this project.

### Render memory

The included Blueprint starts on Render's `standard` instance rather than `starter`. The full CMS artifact is loaded into memory; 512 MB is a risky default for this workload. After you build the real artifact, observe actual memory usage and resize the instance if necessary.

### Artifact persistence

The default Blueprint puts the downloaded artifact at:

```text
/tmp/medsync/cms_medicare_part_b_2024.joblib
```

That works on Render's ephemeral filesystem, but a restart/redeploy can require the artifact to download again.

If using a paid persistent disk, mount it at `/var/data` and set:

```text
MEDSYNC_REFERENCE_ARTIFACT=/var/data/medsync/cms_medicare_part_b_2024.joblib
```

Use one Uvicorn worker initially. Multiple worker processes would each load their own copy of the CMS artifact into memory.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests cover all three scoring views, partial-view behavior, and the multipart FastAPI analysis endpoint.

## Local smoke fixture only

`generate_demo_data.py` is only for testing the wiring. It generates one small CMS-shaped reference CSV and one target CSV.

```bash
python generate_demo_data.py
python scripts/build_cms_reference.py \
  --cms-csv data/smoke/cms_reference_smoke.csv \
  --output artifacts/cms_medicare_part_b_2024.joblib
python main.py \
  --target-data data/smoke/target_smoke.csv \
  --reference-artifact artifacts/cms_medicare_part_b_2024.joblib
```
