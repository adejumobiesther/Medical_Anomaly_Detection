from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import sklearn

from app.config import Settings
from app.constants import ARTIFACT_SCHEMA_VERSION, REFERENCE_ID


class ReferenceNotReadyError(RuntimeError):
    pass


class ReferenceStore:
    def __init__(self, artifact_path: Path):
        self.artifact_path = artifact_path
        self._artifact: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        if self._artifact is not None:
            return self._artifact
        if not self.artifact_path.exists():
            raise ReferenceNotReadyError(
                f"Reference artifact not found at {self.artifact_path}. "
                "Build it from the CMS CSV or configure MEDSYNC_REFERENCE_URL for Render bootstrap."
            )
        artifact = joblib.load(self.artifact_path)
        metadata = artifact.get("metadata", {})
        if metadata.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ReferenceNotReadyError(
                "Reference artifact schema does not match this API version. Rebuild the CMS artifact."
            )
        if metadata.get("reference_id") != REFERENCE_ID:
            raise ReferenceNotReadyError("The configured artifact is not the expected CMS 2024 reference.")
        built_sklearn = metadata.get("build_runtime", {}).get("scikit_learn")
        if built_sklearn and built_sklearn != sklearn.__version__:
            raise ReferenceNotReadyError(
                f"Reference artifact was built with scikit-learn {built_sklearn}, "
                f"but the API is running {sklearn.__version__}. Rebuild the artifact with the pinned requirements."
            )
        self._artifact = artifact
        return artifact

    @property
    def metadata(self) -> dict[str, Any]:
        return self.load()["metadata"]


@lru_cache(maxsize=1)
def get_reference_store() -> ReferenceStore:
    settings = Settings()
    return ReferenceStore(settings.reference_artifact)
