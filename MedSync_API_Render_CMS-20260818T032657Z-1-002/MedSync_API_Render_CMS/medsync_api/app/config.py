from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

from app.constants import REFERENCE_ID


@dataclass(frozen=True)
class PipelineConfig:
    min_peer_size: int = 10
    random_state: int = 42
    n_estimators: int = 300


@dataclass(frozen=True)
class Settings:
    # Keep this temporarily so your current CMS setup continues working
    reference_artifact: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "MEDSYNC_REFERENCE_ARTIFACT",
                f"artifacts/{REFERENCE_ID}.joblib",
            )
        )
    )

    # Registry containing all references MedSync can offer
    reference_registry: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "MEDSYNC_REFERENCE_REGISTRY",
                "reference_registry.json",
            )
        )
    )

    max_upload_mb: int = field(
        default_factory=lambda: int(
            os.getenv("MEDSYNC_MAX_UPLOAD_MB", "50")
        )
    )

    max_output_rows: int = field(
        default_factory=lambda: int(
            os.getenv("MEDSYNC_MAX_OUTPUT_ROWS", "1000")
        )
    )

    api_key: str | None = field(
        default_factory=lambda: os.getenv("MEDSYNC_API_KEY") or None
    )

    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            x.strip()
            for x in os.getenv(
                "MEDSYNC_CORS_ORIGINS",
                "*",
            ).split(",")
            if x.strip()
        )
    )


def load_reference_registry(
    settings: Settings | None = None,
) -> dict[str, Any]:

    settings = settings or Settings()
    path = settings.reference_registry

    if not path.exists():
        raise FileNotFoundError(
            f"Reference registry not found at: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        registry = json.load(f)

    references = registry.get("references")

    if not isinstance(references, list):
        raise ValueError(
            "reference_registry.json must contain a 'references' list."
        )

    if not references:
        raise ValueError(
            "reference_registry.json does not contain any references."
        )

    reference_ids = {
        ref.get("reference_id")
        for ref in references
        if ref.get("reference_id")
    }

    default_reference_id = registry.get(
        "default_reference_id"
    )

    if default_reference_id not in reference_ids:
        raise ValueError(
            "default_reference_id does not match any reference "
            "in reference_registry.json."
        )

    return registry


DEFAULT_CONFIG = PipelineConfig()