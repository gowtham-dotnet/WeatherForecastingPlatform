"""
Frozen copy of the historical dataset used for every reported result.

Open-Meteo's default archive model has changed since the data was first
downloaded, so a re-download no longer reproduces it. The exact file is
kept in data/snapshot/ with its SHA-256 checksum.

Usage:
    python -m src.data.snapshot          # verify and restore to data/processed/
    python -m src.data.snapshot --check  # verify only
"""

from pathlib import Path
import argparse
import hashlib
import json
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshot"
MANIFEST_PATH = SNAPSHOT_DIR / "SNAPSHOT.json"
PROCESSED_PATH = (
    PROJECT_ROOT / "data" / "processed" / "weather_multicity_2019_2024.parquet"
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def snapshot_path():
    return SNAPSHOT_DIR / manifest()["file"]


def verify_snapshot():
    """Raise if the committed snapshot does not match its checksum."""

    expected = manifest()["sha256"]
    actual = sha256(snapshot_path())
    if actual != expected:
        raise ValueError(
            f"Snapshot checksum mismatch: expected {expected}, got {actual}"
        )
    return actual


def processed_is_snapshot():
    """True if data/processed holds the verified snapshot data."""

    return PROCESSED_PATH.exists() and sha256(PROCESSED_PATH) == manifest()["sha256"]


def restore():
    verify_snapshot()
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(snapshot_path(), PROCESSED_PATH)
    if not processed_is_snapshot():
        raise ValueError("Restored file does not match the snapshot checksum.")
    return PROCESSED_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Verify the snapshot without restoring it.")
    args = parser.parse_args()

    info = manifest()
    checksum = verify_snapshot()
    print(f"Snapshot OK: {info['file']} ({info['records']:,} records, "
          f"{info['period'][0]} to {info['period'][1]})")
    print(f"SHA-256: {checksum}")

    if args.check:
        state = "matches" if processed_is_snapshot() else "does NOT match"
        print(f"data/processed copy {state} the snapshot.")
        return

    print(f"Restored to: {restore()}")


if __name__ == "__main__":
    main()
