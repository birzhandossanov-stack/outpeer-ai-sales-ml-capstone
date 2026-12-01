"""Published Capstone assets must stay byte-identical on the product branch (decision D1)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = Path(__file__).with_name("frozen_hashes.json")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_frozen_assets_unchanged():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    changed = [name for name, digest in record.items() if sha(ROOT / name) != digest]
    assert not changed, f"Frozen Capstone files changed: {changed}"
