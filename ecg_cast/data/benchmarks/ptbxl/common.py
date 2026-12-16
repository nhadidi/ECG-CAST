"""File checks used by the relocated PTB-XL preparation scripts."""
import hashlib
import json
from pathlib import Path
import subprocess

UPSTREAM_COMMIT = "238409835ef55358a10bbc3459dfa9aaa91ad5e5"
UPSTREAM_FILES = {
    "clinical_ts/utils/ecg_utils.py": "244714ca658cc8563e644afc085c177ffada37fb98c69ea66ce08686385f5fd3",
    "clinical_ts/data/time_series_dataset_transforms.py": "f32dab9259f0cf14551628ba921ca617b6d59ebbb23e5dfc18f717fb219afaf0",
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def identity(path):
    info = Path(path).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def checked_entry(path, expected_sha):
    before = identity(path)
    actual_sha = sha(path)
    if actual_sha != expected_sha or identity(path) != before:
        raise ValueError(f"Historical bytes failed verification for {path.name}")
    return {"sha256": actual_sha, "file_identity": before}


def upstream_code(checkout):
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Check out upstream commit {UPSTREAM_COMMIT}")
    code = checkout.resolve() / "code"
    for name, expected in UPSTREAM_FILES.items():
        checked_entry(code / name, expected)
    return code


def new_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Choose a new, empty output directory: {path}")
