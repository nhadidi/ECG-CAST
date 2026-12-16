#!/usr/bin/env python3
"""Build restartable native-ADC training shards directly from a verified MIMIC-IV-ECG ZIP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import zipfile

import numpy as np


FORMAT = "mimic-native-int16-v1"
ZIP_ROOT = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
LEAD_INDEX = {name.casefold(): index for index, name in enumerate(LEAD_ORDER)}
CANONICAL_INDICES = tuple(range(len(LEAD_ORDER)))
CALIBRATION_FIELDS = ("baseline", "gain", "unit_scale")
UNIT_SCALE = {"mv": 1.0, "uv": .001, "µv": .001, "μv": .001, "v": 1000.0}
SAMPLES = 5000
SAMPLING_RATE = 500
N_LEADS = len(LEAD_ORDER)
SIGNAL_DTYPE = np.dtype("<i2")
CALIBRATION_DTYPE = np.dtype("<f8")
ADC_MISSING = np.iinfo(SIGNAL_DTYPE).min
RECORD_BYTES = SAMPLES * N_LEADS * SIGNAL_DTYPE.itemsize
RECORD_PATH = re.compile(r"files/p([0-9]{4})/p([0-9]{8})/s([0-9]{8})/([0-9]{8})")
GAIN = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\(([+-]?\d+)\))?/(\S+)")
SHA256 = re.compile(r"[0-9a-f]{64}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path, data, *, durable=True):
    temporary = path.with_name(f".{path.name}.partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    temporary.replace(path)
    if durable:
        sync_dir(path.parent)


def report(root, state, **details):
    status = {"state": state, "pid": os.getpid(), "updated_unix": time.time(), **details}
    write_json(root / "status.json", status, durable=False)
    print(json.dumps(status, sort_keys=True), flush=True)


def archive_fingerprint(archive, receipt):
    verified = json.loads(receipt.read_text(encoding="utf-8"))
    info = archive.stat()
    expected_hash = verified.get("sha256", "")
    verified_archive = verified.get("archive", verified.get("destination", ""))
    received = verified.get("bytes", verified.get("received_bytes"))
    total = verified.get("total", verified.get("total_bytes"))
    if (
        verified.get("state") != "complete"
        or not isinstance(expected_hash, str) or not SHA256.fullmatch(expected_hash)
        or not verified_archive or Path(verified_archive).resolve() != archive.resolve()
        or info.st_size != received or info.st_size != total
        or info.st_mtime > verified["updated_unix"]
    ):
        raise ValueError("Archive no longer matches the completed SHA-256 verification receipt")
    return {"archive_sha256": expected_hash, "archive_bytes": info.st_size,
            "archive_mtime_ns": info.st_mtime_ns}


def read_cohort(cohort):
    paths = []
    studies = set()
    patient_splits = {}
    with cohort.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "study_id", "subject_id", "split"}.issubset(reader.fieldnames or ()):
            raise ValueError("records.csv requires path, study_id, subject_id, and split")
        for row in reader:
            path, study, patient, split = (row[name] for name in ("path", "study_id", "subject_id", "split"))
            match = RECORD_PATH.fullmatch(path)
            if (
                match is None or match.groups() != (patient[:4], patient, study, study)
                or study in studies or split not in {"train", "validation", "test"}
            ):
                raise ValueError(f"Invalid or duplicate waveform ID at records.csv line {reader.line_num}")
            if patient_splits.setdefault(patient, split) != split:
                raise ValueError(f"Patient belongs to multiple splits at records.csv line {reader.line_num}")
            paths.append(path)
            studies.add(study)
    if not paths:
        raise ValueError("records.csv contains no records")
    return paths


def read_member(archive, name, *, minimum, maximum):
    info = archive.getinfo(f"{ZIP_ROOT}/{name}")
    if not minimum <= info.file_size <= maximum:
        raise ValueError(f"Unexpected ZIP member size for {name}")
    # ZipFile verifies the member CRC when the complete payload is read.
    return archive.read(info)


def read_calibration(header, path):
    study = path.rsplit("/", 1)[-1]
    lines = [line.split("#", 1)[0].split() for line in header.decode("utf-8").splitlines()]
    lines = [line for line in lines if line]
    if (
        len(lines) != N_LEADS + 1
        or len(lines[0]) < 4 or lines[0][0] != study
        or int(lines[0][1]) != N_LEADS or float(lines[0][2]) != SAMPLING_RATE
        or int(lines[0][3]) != SAMPLES
    ):
        raise ValueError(f"Invalid WFDB record header for {path}")
    calibration = np.empty((len(CALIBRATION_FIELDS), N_LEADS), dtype=CALIBRATION_DTYPE)
    source_channels = np.full(N_LEADS, -1, dtype=np.intp)
    for channel, line in enumerate(lines[1:]):
        if len(line) != 9 or line[0] != f"{study}.dat" or line[1] != "16":
            raise ValueError(f"Unsupported WFDB signal header for {path}")
        adc = GAIN.fullmatch(line[2])
        destination = LEAD_INDEX.get(line[8].casefold())
        if adc is None or destination is None or source_channels[destination] != -1:
            raise ValueError(f"Invalid WFDB lead or gain for {path}")
        gain = float(adc[1]) or 200.0  # WFDB convention for an unspecified (zero) gain.
        baseline = int(adc[2] if adc[2] is not None else line[4])
        scale = UNIT_SCALE.get(adc[3].casefold())
        if not math.isfinite(gain) or gain <= 0 or scale is None:
            raise ValueError(f"Invalid WFDB physical calibration for {path}")
        calibration[:, destination] = (baseline, gain, scale)
        source_channels[destination] = channel
    return source_channels, calibration


def read_wave(archive, path):
    # The archive lists each record's signal immediately before the header.
    raw = read_member(archive, path + ".dat", minimum=RECORD_BYTES, maximum=RECORD_BYTES)
    header = read_member(archive, path + ".hea", minimum=1, maximum=16384)
    source_channels, calibration = read_calibration(header, path)
    values = np.frombuffer(raw, dtype=SIGNAL_DTYPE).reshape(SAMPLES, N_LEADS)
    if values.min() == ADC_MISSING:
        raise ValueError(f"Missing native samples in technically eligible record {path}")
    if tuple(source_channels) != CANONICAL_INDICES:
        values = np.ascontiguousarray(values[:, source_channels])
    return values, calibration


def file_manifest(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = path.stat()
    return {"bytes": metadata.st_size, "mtime_ns": metadata.st_mtime_ns, "sha256": fingerprint}


def verify_shard(directory, first, stop):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["first_row"], manifest["stop_row"]) != (first, stop):
        raise ValueError(f"Shard row range changed: {directory}")
    for name, dtype, shape in (
        ("signals.npy", SIGNAL_DTYPE, (stop - first, SAMPLES, N_LEADS)),
        ("calibration.npy", CALIBRATION_DTYPE, (stop - first, len(CALIBRATION_FIELDS), N_LEADS)),
    ):
        source = directory / name
        info = source.stat()
        expected = manifest["files"][name]
        if (info.st_size, info.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
            raise ValueError(f"Packed waveform file changed: {source}")
        values = np.load(source, mmap_mode="r", allow_pickle=False)
        if values.shape != shape or values.dtype != dtype or not values.flags.c_contiguous:
            raise ValueError(f"Packed waveform file layout changed: {source}")


def commit_shard(directory, first, sources, archive, pool):
    stage = directory.with_name(f".{directory.name}.partial")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    names = ("signals.npy", "calibration.npy")
    try:
        signals = np.lib.format.open_memmap(stage / names[0], mode="w+", dtype=SIGNAL_DTYPE,
                                            shape=(len(sources), SAMPLES, N_LEADS))
        calibration = np.lib.format.open_memmap(stage / names[1], mode="w+", dtype=CALIBRATION_DTYPE,
                                                shape=(len(sources), len(CALIBRATION_FIELDS), N_LEADS))
        def physical_offset(item):
            return archive.getinfo(f"{ZIP_ROOT}/{item[1]}.dat").header_offset

        ordered = sorted(enumerate(sources), key=physical_offset)

        def load(item):
            row, path = item
            return row, read_wave(archive, path)

        for offset in range(0, len(ordered), 32):
            for row, (values, scale) in pool.map(load, ordered[offset:offset + 32]):
                signals[row] = values
                calibration[row] = scale
        signals.flush()
        calibration.flush()
        del signals, calibration
        files = {name: file_manifest(stage / name) for name in names}
        write_json(stage / "manifest.json", {"first_row": first, "stop_row": first + len(sources), "files": files})
        stage.rename(directory)
        sync_dir(directory.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def prepare(args):
    records = args.cohort / "records.csv"
    paths = read_cohort(records)
    layout = {"format": FORMAT, "rows": len(paths), "records_sha256": digest(records),
              "lead_order": list(LEAD_ORDER), "samples": SAMPLES, "sampling_rate": SAMPLING_RATE,
              "calibration_fields": list(CALIBRATION_FIELDS), "prepare_script_sha256": digest(Path(__file__)),
              "shard_size": args.shard_size, "shard_count": math.ceil(len(paths) / args.shard_size),
              **archive_fingerprint(args.zip, args.receipt)}
    plan_path = args.out / "plan.json"
    shard_root = args.out / "shards"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != layout:
            raise ValueError("Existing packed waveforms use a different cohort, source, script, or shard size")
    else:
        if shard_root.exists() or (args.out / "layout.json").exists():
            raise ValueError("Packed waveform output exists without a build plan")
        write_json(plan_path, layout)
    shard_root.mkdir(exist_ok=True)
    pending = []
    complete = 0
    for index, first in enumerate(range(0, len(paths), args.shard_size)):
        stop = min(first + args.shard_size, len(paths))
        destination = shard_root / f"{index:06d}"
        if destination.exists():
            verify_shard(destination, first, stop)
            complete += stop - first
        else:
            pending.append((destination, first, stop))
    report(args.out, "preparing", completed_rows=complete, rows=len(paths))
    if pending:
        bytes_per_row = RECORD_BYTES + len(CALIBRATION_FIELDS) * N_LEADS * CALIBRATION_DTYPE.itemsize
        needed = (len(paths) - complete) * bytes_per_row
        if shutil.disk_usage(shard_root).free <= needed:
            raise OSError(f"Insufficient disk space for {needed:,} bytes of pending waveform shards")
        with zipfile.ZipFile(args.zip) as archive, ThreadPoolExecutor(max_workers=args.workers) as pool:
            start = time.monotonic()
            existing = complete
            for destination, first, stop in pending:
                commit_shard(destination, first, paths[first:stop], archive, pool)
                complete += stop - first
                rate = (complete - existing) / (time.monotonic() - start)
                report(args.out, "preparing", completed_rows=complete, rows=len(paths), shard=destination.name,
                       records_per_second=round(rate, 2), estimated_seconds_left=round((len(paths) - complete) / rate))
    if digest(records) != layout["records_sha256"] or any(
        layout[key] != value for key, value in archive_fingerprint(args.zip, args.receipt).items()
    ):
        raise ValueError("Archive or cohort changed during waveform preparation")
    write_json(args.out / "layout.json", {**layout, "state": "complete"})
    report(args.out, "complete", completed_rows=complete, rows=len(paths))


def pack_dataset(cohort, archive, receipt, output, *, shard_size=2048, workers=8):
    if shard_size < 1 or workers < 1:
        raise ValueError("Shard size and worker count must be positive")
    args = argparse.Namespace(
        cohort=cohort, zip=archive, receipt=receipt, out=output,
        shard_size=shard_size, workers=workers,
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            prepare(args)
        except Exception as error:
            report(output, "failed", error=repr(error))
            raise
