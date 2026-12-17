"""Verify the released Git LFS model files against the checked-in manifest."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
manifest = json.loads((root / "models/MODEL_MANIFEST.json").read_text())
files = manifest["checkpoints"]
if len(files) != manifest["checkpoint_count"]:
    raise SystemExit("Model manifest count is inconsistent")
for item in files:
    path = root / item["path"]
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        raise SystemExit(f"Missing or incomplete LFS model: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != item["sha256"]:
        raise SystemExit(f"Model checksum mismatch: {path}")
print(f"Verified {len(files)} model checkpoints and SHA-256 checksums")
