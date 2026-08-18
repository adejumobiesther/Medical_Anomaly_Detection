# Deploy MedSync to Render

## 1. Build the CMS artifact outside Render

In Colab (or another machine with enough RAM), run:

```bash
pip install -r requirements.txt
python scripts/build_cms_reference.py \
  --cms-csv "/content/your_actual_cms_2024_provider_service.csv" \
  --output "/content/cms_medicare_part_b_2024.joblib"
```

Save the SHA256 printed by the script.

## 2. Host the artifact

Upload `cms_medicare_part_b_2024.joblib` to a stable HTTPS-accessible object URL. The raw CMS CSV does not go on Render.

## 3. Push this project to GitHub

Do not commit:

- the raw CMS CSV
- the generated `.joblib` artifact
- user target uploads

They are excluded by `.gitignore`.

## 4. Create the Render Blueprint

Create a Blueprint from the repository. `render.yaml` provisions a Python web service and runs:

```text
python scripts/bootstrap_reference.py && uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

## 5. Set secrets/environment values

Required for the default deployment:

```text
MEDSYNC_REFERENCE_URL=<artifact HTTPS URL>
MEDSYNC_REFERENCE_SHA256=<checksum from builder>
MEDSYNC_API_KEY=<strong secret>
MEDSYNC_CORS_ORIGINS=<your frontend origin>
```

Do not leave `MEDSYNC_CORS_ORIGINS=*` for production if the frontend origin is known.

## 6. Deploy and verify

Check:

```text
GET /health
GET /schema
GET /references
```

Then upload a target file to:

```text
POST /validate
```

Review `peer_coverage`. Resolve unmatched specialty/entity/state mappings before relying on the analysis.

Finally test:

```text
POST /analyze
```

## 7. Watch memory

The Blueprint starts at Render `standard`. The real CMS artifact is much larger than the smoke-test artifact, so check memory after the first real deployment and resize the instance if necessary.

## Optional persistent disk

Without a disk, Render may download the artifact again after restart/redeploy. On a paid service, attach a disk at `/var/data` and change:

```text
MEDSYNC_REFERENCE_ARTIFACT=/var/data/medsync/cms_medicare_part_b_2024.joblib
```
