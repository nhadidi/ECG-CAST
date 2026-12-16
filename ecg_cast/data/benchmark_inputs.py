#!/usr/bin/env python3
"""Bind verified prepared 250 Hz datasets to their downstream trainer."""

import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re


from ecg_cast.paths import CONFIGS
from .verification import input_receipt_path, require_verified_inputs, verify_data, write_receipt


LOCKS = json.loads((CONFIGS / "benchmarks/data/prepared-input-fingerprints.json").read_text())["tasks"]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def persisted(path, value):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Manifest already exists with different contents at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def cpsc_training_files(data_root, expected):
    import numpy as np

    relative = Path("cpsc250/processed")
    data = data_root / relative
    with (data / "records.csv").open(newline="") as stream:
        records = [row["record_id"] for row in csv.DictReader(stream)]
    with np.load(data / "splits.npz", allow_pickle=False) as splits:
        train = splits["train"]
    if train.ndim != 1 or train.dtype.kind not in "iu" or (train < 0).any() or (train >= len(records)).any():
        raise ValueError("Invalid CPSC-Extra training rows")
    names = sorted(records[index] for index in train)
    if (len(names) != expected["files"] or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names)):
        raise ValueError("Invalid CPSC-Extra training waveform membership")
    files = []
    for name in names:
        path = relative / "native500" / (name + ".npy")
        local = data_root / path
        files.append({"relative_path": path.as_posix(), "bytes": local.stat().st_size,
                      "sha256": fingerprint(local), "role": "train"})
    payload = [[item["relative_path"], item["bytes"], item["sha256"]] for item in files]
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    if digest != expected["ordered_relative_path_bytes_sha256_list_digest"]:
        raise ValueError("CPSC-Extra training waveform membership or bytes differ from the archived input pack")
    return files


def write_manifest(task, data_root, output):
    spec = LOCKS[task]
    files = list(spec["files"])
    if "cpsc_train_native500" in spec:
        files += cpsc_training_files(data_root, spec["cpsc_train_native500"])
    persisted(output, {"schema_version": 1, "files": [{"dataset": task, **item} for item in files]})



def echo_masks(data_root):
    import numpy as np

    root = data_root / "echonext250"
    expected = {Path(entry["relative_path"]).name: entry for entry in LOCKS["echonext"]["files"]}
    for split, count in (("train", 72475), ("val", 4626)):
        source = np.load(root / "raw" / f"EchoNext_{split}_waveforms.npy", mmap_mode="r", allow_pickle=False)
        if source.shape != (count, 1, 2500, 12) or source.dtype != np.float64:
            raise ValueError(f"Unexpected released EchoNext waveform shape or dtype for {split}")
        # The archived masks mark every record finite. The runtime verifier
        # separately checks that these waveform bytes match the same release.
        mask_name = f"{split}_finite_input_mask.npy"
        buffer = BytesIO()
        np.save(buffer, np.ones(count, dtype=bool), allow_pickle=False)
        payload = buffer.getvalue()
        if hashlib.sha256(payload).hexdigest() != expected[mask_name]["sha256"]:
            raise ValueError(f"Could not reproduce the archived {split} finite mask")
        path = root / "processed" / mask_name
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"EchoNext mask already exists with different contents at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(payload)


def bind_inputs(task, data_root, run_dir):
    """Verify prepared data and write the manifest and receipts for one run."""
    data_root = Path(data_root).resolve(strict=True)
    run_dir = Path(run_dir).resolve()
    spec = LOCKS[task]
    manifest = run_dir / spec["relative_manifest_path"]
    write_manifest(task, data_root, manifest)
    reports = run_dir / "reports"
    train_receipt = input_receipt_path(reports, task)
    test_receipt = input_receipt_path(reports, task, include_test=spec["separate_test_receipt"])
    if test_receipt.exists():
        checked = require_verified_inputs(test_receipt, task, include_test=True, manifest_path=manifest)
    else:
        checked = verify_data(data_root, manifest, test_receipt, dataset=task, include_test=True)
        if checked["state"] != "verified":
            raise ValueError(f"Prepared dataset failed verification. See {test_receipt}")
    if Path(checked["data_root"]).resolve() != data_root:
        raise ValueError("The verification receipt belongs to a different prepared data root")

    # Both receipts attest to the same byte checks. Derive the train-only
    # receipt without hashing the large waveform packs a second time.
    if train_receipt != test_receipt:
        if train_receipt.exists():
            old = require_verified_inputs(train_receipt, task, manifest_path=manifest)
            if Path(old["data_root"]).resolve() != data_root:
                raise ValueError("The training receipt belongs to another prepared data root")
        else:
            train = [item for item in checked["files"] if item["role"] != "test"]
            held_out = [item["relative_path"] for item in checked["files"] if item["role"] == "test"]
            receipt = {**checked, "files": train, "test_integrity_included": False,
                       "excluded_test_files": held_out, "files_verified": len(train),
                       "bytes_verified": sum(item["bytes"] for item in train)}
            receipt.pop("pre_run_verification", None)
            write_receipt(train_receipt, receipt)
    print(f"Verified {task} ({checked['files_verified']} files) in {run_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("manifest", help="Write the trainer's expected file manifest")
    create.add_argument("--output", type=Path, required=True)
    bind = sub.add_parser("verify", help="Verify the prepared dataset for a 250 Hz S4 run")
    bind.add_argument("--run-dir", type=Path, required=True)
    echo = sub.add_parser("echo-masks", help="Rebuild the checked EchoNext finite-mask files")
    echo.add_argument("--data-root", type=Path, required=True)
    for command in (create, bind):
        command.add_argument("task", choices=LOCKS)
        command.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve(strict=True)
    if args.action == "manifest":
        write_manifest(args.task, data_root, args.output.resolve())
    elif args.action == "echo-masks":
        echo_masks(data_root)
    else:
        bind_inputs(args.task, data_root, args.run_dir)


if __name__ == "__main__":
    main()
