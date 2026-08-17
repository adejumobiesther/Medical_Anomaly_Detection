from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import PipelineConfig
from app.constants import REFERENCE_BUILD_FIELDS, REFERENCE_ID
from app.pipeline.reference_builder import build_reference_artifact
from app.utils.data_loader import load_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the reusable MedSync CMS 2024 reference artifact from the single CMS Provider & Service CSV."
    )
    parser.add_argument("--cms-csv", required=True, help="Path to the CMS 2024 Provider & Service CSV used in the notebook.")
    parser.add_argument(
        "--output",
        default=f"artifacts/{REFERENCE_ID}.joblib",
        help="Output artifact loaded by the FastAPI service.",
    )
    parser.add_argument("--min-peer-size", type=int, default=10)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--compress", type=int, default=3, help="joblib compression level (0-9).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Loading the CMS CSV using only MedSync-recognized columns...")
    cms = load_csv(args.cms_csv, canonical_fields=REFERENCE_BUILD_FIELDS)
    print(f"Loaded {len(cms):,} rows and {cms['npi'].nunique():,} providers.")
    print("Building peer distributions and the three reference views...")
    artifact = build_reference_artifact(
        cms,
        config=PipelineConfig(
            min_peer_size=args.min_peer_size,
            n_estimators=args.n_estimators,
            random_state=args.random_state,
        ),
        source_name=Path(args.cms_csv).name,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output, compress=args.compress)
    size_mb = output.stat().st_size / (1024 * 1024)
    digest = hashlib.sha256()
    with output.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    print(f"Saved {output} ({size_mb:.1f} MB)")
    print(f"SHA256: {digest.hexdigest()}")
    print("Reference metadata:")
    for key, value in artifact["metadata"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
