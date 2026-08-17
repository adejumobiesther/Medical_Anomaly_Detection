from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    settings = Settings()
    target = settings.reference_artifact
    expected_sha = os.getenv("MEDSYNC_REFERENCE_SHA256", "").strip().lower()

    if target.exists():
        if expected_sha and sha256_file(target) != expected_sha:
            print("Existing reference artifact failed SHA256 verification; removing it.", file=sys.stderr)
            target.unlink()
        else:
            print(f"Reference artifact ready: {target}")
            return

    url = os.getenv("MEDSYNC_REFERENCE_URL", "").strip()
    if not url:
        raise SystemExit(
            "CMS reference artifact is missing. Set MEDSYNC_REFERENCE_ARTIFACT to a bundled file, "
            "or set MEDSYNC_REFERENCE_URL so Render can download the artifact before Uvicorn starts."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".download")
    print(f"Downloading CMS reference artifact to {target} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "MedSync-Reference-Bootstrap/1.0"})
    with urllib.request.urlopen(request, timeout=600) as response, temp.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)

    if expected_sha:
        actual = sha256_file(temp)
        if actual != expected_sha:
            temp.unlink(missing_ok=True)
            raise SystemExit(f"Reference artifact SHA256 mismatch: expected {expected_sha}, got {actual}")
    temp.replace(target)
    print(f"Reference artifact ready: {target}")


if __name__ == "__main__":
    main()
