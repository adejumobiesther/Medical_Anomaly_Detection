from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import sklearn

from app.config import Settings, load_reference_registry
from app.constants import ARTIFACT_SCHEMA_VERSION


class ReferenceNotReadyError(RuntimeError):
    pass


class ReferenceStore:
    def __init__(
        self,
        artifact_path: Path,
        reference_id: str,
    ):
        self.artifact_path = artifact_path
        self.reference_id = reference_id
        self._artifact: dict[str, Any] | None = None

    def load(self) -> dict[str, Any]:
        if self._artifact is not None:
            return self._artifact

        if not self.artifact_path.exists():
            raise ReferenceNotReadyError(
                f"Reference artifact '{self.reference_id}' "
                f"not found at {self.artifact_path}."
            )

        artifact = joblib.load(self.artifact_path)
        metadata = artifact.get("metadata", {})

        # Check artifact format
        if metadata.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ReferenceNotReadyError(
                f"Reference '{self.reference_id}' uses an "
                "incompatible artifact schema."
            )

        # Make sure we did not accidentally load the wrong artifact
        artifact_reference_id = metadata.get("reference_id")

        if artifact_reference_id != self.reference_id:
            raise ReferenceNotReadyError(
                f"Reference registry requested '{self.reference_id}', "
                f"but the artifact identifies itself as "
                f"'{artifact_reference_id}'."
            )

        # Check sklearn compatibility
        built_sklearn = (
            metadata.get("build_runtime", {})
            .get("scikit_learn")
        )

        if built_sklearn and built_sklearn != sklearn.__version__:
            raise ReferenceNotReadyError(
                f"Reference '{self.reference_id}' was built with "
                f"scikit-learn {built_sklearn}, but the API is "
                f"running {sklearn.__version__}."
            )

        self._artifact = artifact
        return artifact

    @property
    def metadata(self) -> dict[str, Any]:
        return self.load()["metadata"]


def get_reference_definition(
    reference_id: str | None = None,
) -> dict[str, Any]:

    settings = Settings()
    registry = load_reference_registry(settings)

    selected_id = (
        reference_id
        or registry["default_reference_id"]
    )

    for ref in registry["references"]:
        if (
            ref.get("reference_id") == selected_id
            and ref.get("enabled", True)
        ):
            return ref

    raise ReferenceNotReadyError(
        f"Reference '{selected_id}' is not available."
    )


@lru_cache(maxsize=16)
def get_reference_store(
    reference_id: str | None = None,
) -> ReferenceStore:

    settings = Settings()
    registry = load_reference_registry(settings)

    selected_id = (
        reference_id
        or registry["default_reference_id"]
    )

    ref = get_reference_definition(selected_id)

    artifact_path_value = ref.get("artifact_path")

    if not artifact_path_value:
        raise ReferenceNotReadyError(
            f"Reference '{selected_id}' does not define "
            "an artifact_path."
        )

    artifact_path = Path(artifact_path_value)

    if not artifact_path.is_absolute():
        artifact_path = (
            settings.reference_registry.parent
            / artifact_path
        )

    # Keep the current environment-variable setup working
    # for the default reference.
    if (
        selected_id == registry["default_reference_id"]
        and settings.reference_artifact.exists()
    ):
        artifact_path = settings.reference_artifact

    return ReferenceStore(
        artifact_path=artifact_path,
        reference_id=selected_id,
    )