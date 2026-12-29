"""Publish complete immutable directories and verify snapshot files on read."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def publish(stage: Path, root: Path, metadata: dict) -> Path:
    files = {p.name: file_hash(p) for p in sorted(stage.iterdir())}
    payload = {**metadata, "files": files}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    destination = root / digest
    write_json(stage / "manifest.json", {**payload, "id": digest})
    try:
        stage.rename(destination)
    except OSError:
        if not destination.is_dir():
            raise
        existing = json.loads((destination / "manifest.json").read_text())
        if existing != {**payload, "id": digest} or any(
            file_hash(destination / name) != value for name, value in files.items()
        ):
            raise ValueError(f"Existing snapshot failed integrity check: {destination}") from None
    write_json(root / "current.json", {"id": digest})
    return destination


def read_table(directory: Path, name: str, manifest: dict):
    path = directory / name
    if file_hash(path) != manifest["files"][name]:
        raise ValueError(f"Checksum mismatch for {name}")
    return pq.read_table(path)
