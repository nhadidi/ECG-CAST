#!/usr/bin/env python3
"""Verify prepared ECG files against the benchmark fingerprints."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time



def input_receipt_path(reports, task, *, include_test=False, allow_legacy=True):
    """Locate an input receipt while accepting older prepared workspaces."""
    reports = Path(reports)
    suffix = "_with_test" if include_test else ""
    current = reports / f"{task}_verified_inputs{suffix}.json"
    legacy = reports / f"migration_{task}{suffix}.json"
    if allow_legacy and not current.exists() and legacy.is_file():
        return legacy
    return current


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, progress=None):
    digest = hashlib.sha256()
    count = 0
    last_report = time.monotonic()
    with Path(path).open("rb") as stream:
        before = os.fstat(stream.fileno())
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
            count += len(block)
            if progress is not None and time.monotonic() - last_report >= 10:
                progress(count)
                last_report = time.monotonic()
        after = os.fstat(stream.fileno())
    identity_before = local_identity(before)
    identity_after = local_identity(after)
    if identity_before != identity_after or count != after.st_size:
        raise RuntimeError("File changed during hashing")
    return digest.hexdigest(), identity_after


def local_identity(stat):
    return {
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def write_receipt(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def safe_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe relative manifest path: {relative}")
    candidate = root / relative
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path leaves data root: {relative}")
    return candidate


def verify_data(data_root, manifest_path, output, dataset="all", include_test=False, progress=None):
    data_root = Path(data_root).resolve()
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema_version")
    manifest_digest, _ = sha256_file(manifest_path)
    entries = [item for item in manifest["files"] if dataset == "all" or item["dataset"] == dataset]
    if not entries:
        raise ValueError(f"No manifest entries for dataset {dataset!r}")
    excluded = [item["relative_path"] for item in entries if item["role"] == "test" and not include_test]
    entries = [item for item in entries if include_test or item["role"] != "test"]
    receipt = {
        "schema_version": 1,
        "state": "verifying",
        "started_utc": utc_now(),
        "data_root": str(data_root),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_digest,
        "dataset": dataset,
        "test_integrity_included": include_test,
        "test_outcomes_parsed": False,
        "test_metrics_computed": False,
        "excluded_test_files": excluded,
        "identity_policy": "Source SHA256 and bytes establish identity; local inode/device/mtime are recorded separately.",
        "source_receipts": [],
        "files": [],
    }
    write_receipt(output, receipt)
    for source in manifest.get("source_receipts", []):
        item = dict(source)
        path = safe_path(manifest_path.parent, source["relative_path"])
        try:
            digest, identity = sha256_file(path)
            item.update(local_path=str(path), observed_sha256=digest, local_identity=identity)
            item["state"] = "verified" if digest == source["sha256"] else "failed"
            if item["state"] != "verified":
                item["error"] = "Preserved source receipt SHA256 mismatch"
        except (OSError, ValueError, RuntimeError) as error:
            item.update(state="failed", error=str(error))
        receipt["source_receipts"].append(item)
    if any(item["state"] != "verified" for item in receipt["source_receipts"]):
        receipt.update(state="failed", completed_utc=utc_now(), error="Source receipt verification failed; no dataset files hashed")
        write_receipt(output, receipt)
        return receipt
    last_flush = time.monotonic()
    for file_index, expected in enumerate(entries):
        item = dict(expected)
        report_file = len(entries) <= 25 or file_index % 100 == 0
        if progress is not None and report_file:
            progress({"event": "verifying", "path": expected["relative_path"], "bytes": expected["bytes"]})
        try:
            path = safe_path(data_root, expected["relative_path"])
            item["local_path"] = str(path)
            observed = path.stat()
            item["local_identity"] = local_identity(observed)
            if observed.st_size != expected["bytes"]:
                raise RuntimeError(f"Byte count mismatch: expected {expected['bytes']}, found {observed.st_size}")
            def hash_progress(count):
                if progress is not None:
                    progress({"event": "hash_progress", "path": expected["relative_path"], "bytes": count})
            digest, identity = sha256_file(path, hash_progress)
            item.update(observed_sha256=digest, local_identity=identity)
            if digest != expected["sha256"]:
                raise RuntimeError("SHA256 mismatch")
            item["state"] = "verified"
        except (OSError, ValueError, RuntimeError) as error:
            item.update(state="failed", error=str(error))
        receipt["files"].append(item)
        if item["state"] != "verified" or time.monotonic() - last_flush >= 2:
            write_receipt(output, receipt)
            last_flush = time.monotonic()
        if progress is not None and (report_file or item["state"] != "verified"):
            progress({"event": item["state"], "path": expected["relative_path"], "error": item.get("error")})
    failures = sum(item["state"] != "verified" for item in receipt["files"])
    receipt.update(
        state="verified" if not failures else "failed",
        completed_utc=utc_now(),
        files_verified=len(entries) - failures,
        files_failed=failures,
        bytes_verified=sum(item["bytes"] for item in receipt["files"] if item["state"] == "verified"),
    )
    write_receipt(output, receipt)
    return receipt


def require_verified_inputs(receipt_path, dataset, include_test=False, *, manifest_path):
    """Check a completed hash receipt and frozen local file identities before a run.

    Run ``verify_data`` after preparing or relocating the data. This guard hashes the small
    manifest/source receipts and checks the recorded identities of required
    dataset files. If data changes, rerun full verification before training.
    It does not replace initial SHA256 verification or detect modifications
    that deliberately restore every recorded filesystem identity attribute.
    """
    receipt_path = Path(receipt_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    if manifest.get("schema_version") != 1 or receipt.get("schema_version") != 1:
        raise RuntimeError("Unsupported verification manifest or receipt schema")
    if receipt.get("state") != "verified":
        raise RuntimeError("Dataset hash verification has not completed successfully")
    if receipt.get("dataset") not in (dataset, "all"):
        raise RuntimeError("Verification receipt belongs to a different dataset")
    data_root = Path(receipt["data_root"]).resolve()
    manifest_digest, _ = sha256_file(manifest_path)
    if receipt.get("manifest_sha256") != manifest_digest:
        raise RuntimeError("Expected input manifest changed; rerun dataset verification")
    expected = [item for item in manifest["files"]
                if item["dataset"] == dataset and (include_test or item["role"] != "test")]
    if not expected:
        raise RuntimeError(f"No expected files for dataset {dataset!r}")
    observed = {item["relative_path"]: item for item in receipt["files"]}
    source_observed = {item["relative_path"]: item for item in receipt["source_receipts"]}
    for source in manifest.get("source_receipts", []):
        saved = source_observed.get(source["relative_path"], {})
        if saved.get("state") != "verified" or saved.get("observed_sha256") != source["sha256"]:
            raise RuntimeError("Required preserved source receipt was not verified")
        digest, _ = sha256_file(safe_path(manifest_path.parent, source["relative_path"]))
        if digest != source["sha256"]:
            raise RuntimeError("Preserved source receipt changed; rerun dataset verification")
    for item in expected:
        saved = observed.get(item["relative_path"], {})
        if (saved.get("state") != "verified" or saved.get("observed_sha256") != item["sha256"]
                or saved.get("bytes") != item["bytes"]):
            raise RuntimeError(f"Required file has no valid SHA256 receipt: {item['relative_path']}")
        path = safe_path(data_root, item["relative_path"])
        if local_identity(path.stat()) != saved.get("local_identity"):
            raise RuntimeError(f"Input identity changed; rerun dataset verification: {item['relative_path']}")
    receipt_digest, _ = sha256_file(receipt_path)
    checked = {
        "state": "verified",
        "dataset": dataset,
        "receipt_path": str(receipt_path),
        "receipt_sha256": receipt_digest,
        "manifest_sha256": manifest_digest,
        "files_checked": len(expected),
        "bytes_previously_hashed": sum(item["bytes"] for item in expected),
        "check": "Preserved source receipt SHA256 plus unchanged local file identities after full data hashing",
        "test_integrity_required": include_test,
        "test_outcomes_parsed": False,
    }
    receipt["pre_run_verification"] = checked
    return receipt
