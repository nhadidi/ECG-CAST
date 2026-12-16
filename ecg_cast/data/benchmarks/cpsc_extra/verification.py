"""Verify local copies of the CPSC-Extra release and its study input lock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
from pathlib import Path
import subprocess

UPSTREAM_COMMIT = "238409835ef55358a10bbc3459dfa9aaa91ad5e5"
RELEASE_MANIFEST_SHA = (
    "f29c2609343c38734f3a3d62be4a9052ca56a9e560e7ad2efc2118563fca2473"
)
LABEL_MAPPING_SHA = "3a741e70b783f5ea0b70e5da6900fa9ef401ee0cb56f4460724cb244844aea40"
ORIGINAL_LOCK_SHA = "9e7009de86957acb5034b33afc20b175337241d5d307fa7de60b6b6af0d62a2e"
RELEASE_URL = "https://physionet.org/files/challenge-2021/1.0.3/"
SOURCE_FILES = (
    "code/clinical_ts/utils/ecg_utils.py",
    "code/clinical_ts/utils/stratify.py",
    "code/clinical_ts/data/time_series_dataset_utils.py",
    "code/clinical_ts/data/time_series_dataset_transforms.py",
    "code/main_lite_base.py",
    "code/main_lite_ecg.py",
    "Label mappings 2021.xlsx",
)
RUNTIME_FILES = (
    "classes.json",
    "class_groups.json",
    "records.csv",
    "splits.npz",
    "targets.npy",
    "validation_250_map.npz",
    "validation_250_windows.npy",
    "test_250_map.npz",
    "test_250_windows.npy",
)
PREFIX = "data/processed/"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def identity(path):
    info = Path(path).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def check(path, expected):
    before = identity(path)
    if sha(path) != expected or identity(path) != before:
        raise ValueError(f"SHA256 verification failed for {path.name}")
    return dict(sha256=expected, identity=before)


def upstream_code(checkout):
    git = ["git", "-C", str(checkout)]
    revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Check out upstream commit {UPSTREAM_COMMIT}")
    subprocess.run(
        git + ["diff", "--quiet", UPSTREAM_COMMIT, "--", *SOURCE_FILES], check=True
    )
    check(checkout / SOURCE_FILES[-1], LABEL_MAPPING_SHA)
    return checkout.resolve() / "code"


def new_root(root, source):
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Source and output must be separate directories")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"Choose a new, empty output directory: {root}")


def verify_release(raw, manifest, workers):
    check(manifest, RELEASE_MANIFEST_SHA)
    entries = {}
    for line in manifest.read_text().splitlines():
        fields = line.split()
        if len(fields) == 2:
            digest, path = fields
            path = path.lstrip("./")
            if path.startswith("training/cpsc_2018_extra/") and path.endswith(
                (".hea", ".mat")
            ):
                entries[Path(path).name] = (path, digest)
    actual = {path.name for suffix in ("*.hea", "*.mat") for path in raw.glob(suffix)}
    if len(entries) != 6906 or actual != set(entries):
        raise ValueError(
            "Expected the exact 3,453 CPSC-Extra header and waveform pairs"
        )

    def verify(entry):
        name, (_, digest) = entry
        return check(raw / name, digest)["identity"][2]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        nbytes = sum(executor.map(verify, sorted(entries.items())))
    return dict(
        state="passed",
        source=RELEASE_URL,
        records=3453,
        files=len(entries),
        bytes=nbytes,
        sha256_manifest=RELEASE_MANIFEST_SHA,
        verified_files_sha256={name: pair[1] for name, pair in sorted(entries.items())},
        source_paths={name: pair[0] for name, pair in sorted(entries.items())},
    )


def bind_prepared(source, root, original_lock):
    check(original_lock, ORIGINAL_LOCK_SHA)
    original = json.loads(original_lock.read_text())["files"]
    names = list(RUNTIME_FILES) + sorted(
        name.removeprefix(PREFIX)
        for name in original
        if name.startswith(PREFIX + "native500/") and re.fullmatch(r"Q[0-9]+\.npy", Path(name).name)
    )
    if len(names) - len(RUNTIME_FILES) != 3453:
        raise ValueError("Original lock must contain 3,453 native waveform hashes")
    files = {
        PREFIX + name: check(source / name, original[PREFIX + name]["sha256"])
        for name in names
    }
    new_root(root, source)
    for name in names:
        target = root / PREFIX / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((source / name).resolve(strict=True))
    write_json(
        root / "reports/input_lock.json",
        dict(
            files=files,
            source_hz=500,
            model_rates=[250],
            n_records=3441,
            n_labels=33,
        ),
    )
