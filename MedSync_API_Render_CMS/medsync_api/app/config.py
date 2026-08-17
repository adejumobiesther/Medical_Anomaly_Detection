from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from app.constants import REFERENCE_ID


@dataclass(frozen=True)
class PipelineConfig:
    min_peer_size: int = 10
    random_state: int = 42
    n_estimators: int = 300


@dataclass(frozen=True)
class Settings:
    reference_id: str = REFERENCE_ID
    reference_artifact: Path = field(default_factory=lambda: Path(
        os.getenv(
            "MEDSYNC_REFERENCE_ARTIFACT",
            f"artifacts/{REFERENCE_ID}.joblib",
        )
    ))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MEDSYNC_MAX_UPLOAD_MB", "50")))
    max_output_rows: int = field(default_factory=lambda: int(os.getenv("MEDSYNC_MAX_OUTPUT_ROWS", "1000")))
    api_key: str | None = field(default_factory=lambda: os.getenv("MEDSYNC_API_KEY") or None)
    cors_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        x.strip()
        for x in os.getenv("MEDSYNC_CORS_ORIGINS", "*").split(",")
        if x.strip()
    ))


DEFAULT_CONFIG = PipelineConfig()
