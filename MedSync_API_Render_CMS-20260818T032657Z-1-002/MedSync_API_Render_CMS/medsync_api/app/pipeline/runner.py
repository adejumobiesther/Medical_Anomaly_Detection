from __future__ import annotations

import pandas as pd

from app.config import PipelineConfig
from app.pipeline.reference_builder import build_reference_artifact
from app.pipeline.scoring import score_target
from app.utils.data_loader import inspect_target_dataframe, validate_reference_dataframe


def run_analysis(reference_df: pd.DataFrame, target_df: pd.DataFrame, config: PipelineConfig | None = None):
    """In-memory reference -> target runner used for research tests, not the Render request path."""
    reference = validate_reference_dataframe(reference_df)
    target, inspection = inspect_target_dataframe(target_df)
    artifact = build_reference_artifact(reference, config=config)
    return {
        "artifact": artifact,
        "inspection": inspection,
        "ensemble": score_target(target, artifact),
    }
