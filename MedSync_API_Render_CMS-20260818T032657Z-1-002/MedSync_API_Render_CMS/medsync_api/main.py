from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.constants import REFERENCE_ID
from app.pipeline.response import build_provider_records
from app.pipeline.scoring import score_target
from app.reference_store import ReferenceStore
from app.utils.data_loader import inspect_target_dataframe, load_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score an external target CSV against the prebuilt CMS 2024 reference.")
    parser.add_argument("--target-data", required=True, help="One user/provider-service CSV to analyze.")
    parser.add_argument("--reference-artifact", default=f"artifacts/{REFERENCE_ID}.joblib")
    parser.add_argument("--output", default="outputs/results.json")
    parser.add_argument("--limit", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_raw = load_csv(args.target_data)
    target, inspection = inspect_target_dataframe(target_raw)
    artifact = ReferenceStore(Path(args.reference_artifact),REFERENCE_ID,).load()
    scored = score_target(target, artifact)
    records = build_provider_records(scored, args.limit)
    output = {
        "reference": artifact["metadata"],
        "input": inspection,
        "results": records,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(scored[["npi", "overall_risk_score", "n_valid_views", "priority_rank"]].head(20).to_string(index=False))
    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()
