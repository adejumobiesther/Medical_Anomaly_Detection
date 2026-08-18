# MedSync CMS / Render refactor

## Removed

- Four-file reference/target architecture.
- Synthetic provider/service files as a production dependency.
- Per-request reference fitting.

## Added

- One-file CMS 2024 reference builder.
- One-file external target scoring.
- Prebuilt `.joblib` CMS reference artifact with schema/runtime metadata.
- Notebook-aligned Service Billing, Service Utilization, and Financial Payment views.
- Partial-view scoring.
- Reference-aware peer coverage validation for external specialty/entity/state values.
- FastAPI `/schema`, `/references`, `/validate`, `/analyze`, and `/health` endpoints.
- Optional `X-API-Key` protection and configurable CORS.
- Render Blueprint, reference bootstrap download, SHA256 verification, and Python/runtime pinning.
- Memory-oriented CMS build improvements (needed-column reads, categoricals, sequential view builds, compact View 1 peer profile).
- Tests for all three views, partial views, API analysis, validation, and schema.
