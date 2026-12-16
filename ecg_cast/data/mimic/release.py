"""Verify and extract the pinned public MIMIC-IV-ECG release."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

from .cohort import file_digest


CONFIG = Path(__file__).with_name("release.json")


def _write_receipt(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_archive(archive, receipt, expected):
    info = archive.stat()
    if info.st_size != expected["bytes"]:
        raise ValueError("Expected the complete MIMIC-IV-ECG v1.0 ZIP")
    identity = {
        "archive": str(archive),
        "bytes": info.st_size,
        "total": expected["bytes"],
        "sha256": expected["sha256"],
        "archive_mtime_ns": info.st_mtime_ns,
        "archive_ctime_ns": info.st_ctime_ns,
        "archive_inode": info.st_ino,
        "archive_device": info.st_dev,
        "state": "complete",
    }
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if all(saved.get(key) == value for key, value in identity.items()):
            return
    print(f"Verifying {archive}", flush=True)
    digest = file_digest(archive)
    current = archive.stat()
    if digest != expected["sha256"] or (
        current.st_size, current.st_mtime_ns, current.st_ctime_ns, current.st_ino, current.st_dev
    ) != (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino, info.st_dev):
        raise ValueError("MIMIC-IV-ECG ZIP differs from the verified release")
    _write_receipt(receipt, {**identity, "updated_unix": time.time()})


def _safe_member(name, prefix=""):
    if not name.startswith(prefix):
        raise ValueError(f"ZIP member outside the release: {name}")
    relative = name.removeprefix(prefix)
    path = PurePosixPath(relative)
    if not relative or path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError(f"Unsafe ZIP member path: {name}")
    return path.as_posix()


def _stage_manifest(source, name, destination, expected_hash):
    if destination.exists():
        if file_digest(destination) != expected_hash:
            raise ValueError("The existing release checksum manifest differs")
        return
    with TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        with source.open(name) as incoming, temporary.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        if file_digest(temporary) != expected_hash:
            raise ValueError("The release checksum manifest differs")
        temporary.replace(destination)


def _import_index(db, manifest):
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, expected_sha256 TEXT NOT NULL, "
        "verified_size INTEGER, verified_mtime_ns INTEGER)"
    )
    expected_count = db.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    if expected_count:
        with manifest.open() as stream:
            if expected_count == sum(1 for _ in stream):
                return expected_count
        db.execute("DELETE FROM files")

    def entries():
        with manifest.open() as stream:
            for line in stream:
                digest, name = line.rstrip("\n").split(None, 1)
                if len(digest) != 64:
                    raise ValueError("Invalid release checksum manifest")
                yield _safe_member(name.lstrip("*").removeprefix("./")), digest

    db.executemany("INSERT INTO files(path, expected_sha256) VALUES (?, ?)", entries())
    db.commit()
    return db.execute("SELECT COUNT(*) FROM files").fetchone()[0]


def _extract_file(source, info, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".extracting")
    digest = hashlib.sha256()
    count = 0
    with source.open(info) as incoming, temporary.open("wb") as outgoing:
        while block := incoming.read(1024 * 1024):
            outgoing.write(block)
            digest.update(block)
            count += len(block)
    if count != info.file_size or digest.hexdigest() != expected:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for release member {info.filename}")
    temporary.replace(destination)


def extract_release(archive, output, config=None):
    specification = json.loads(CONFIG.read_text()) if config is None else config
    expected = specification["archive"]
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    verify_archive(archive, output / "archive_verified.json", expected)
    prefix = expected["zip_root"] + "/"
    manifest = raw / "SHA256SUMS.txt"
    status = output / "release_verification.json"

    with ZipFile(archive) as source, sqlite3.connect(output / "release_verification.sqlite") as db:
        _stage_manifest(source, prefix + manifest.name, manifest, expected["manifest_sha256"])
        expected_count = _import_index(db, manifest)
        seen = 0
        last_commit = time.monotonic()
        for info in source.infolist():
            if info.is_dir():
                continue
            relative = _safe_member(info.filename, prefix)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Unexpected symbolic link in release ZIP")
            destination = raw / relative
            if destination.is_symlink() or any(parent.is_symlink() for parent in destination.parents):
                raise ValueError("Symbolic link in waveform extraction destination")
            entry = db.execute(
                "SELECT expected_sha256, verified_size, verified_mtime_ns FROM files WHERE path=?",
                (relative,),
            ).fetchone()
            if entry is None:
                if relative == manifest.name:
                    continue
                raise ValueError(f"Unmanifested release member {relative}")
            expected_hash, verified_size, verified_mtime = entry
            if destination.exists():
                info_on_disk = destination.stat()
                if (info_on_disk.st_size, info_on_disk.st_mtime_ns) == (verified_size, verified_mtime):
                    continue
                matches = info_on_disk.st_size == info.file_size and file_digest(destination) == expected_hash
            else:
                matches = False
            if not matches:
                _extract_file(source, info, destination, expected_hash)
                info_on_disk = destination.stat()
            db.execute("UPDATE files SET verified_size=?, verified_mtime_ns=? WHERE path=?",
                       (info_on_disk.st_size, info_on_disk.st_mtime_ns, relative))
            seen += 1
            if time.monotonic() - last_commit >= 10:
                db.commit()
                _write_receipt(status, {"state": "extracting", "verified_this_session": seen})
                last_commit = time.monotonic()

        count = db.execute("SELECT COUNT(*) FROM files WHERE verified_size IS NOT NULL").fetchone()[0]
        if count != expected_count:
            raise ValueError(f"Release ZIP is missing manifest entries ({count}/{expected_count})")
        _write_receipt(status, {"state": "complete", "verified_files": count})
    return raw
