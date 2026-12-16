"""Prepare CPSC 2018, Georgia, and Ningbo from the Challenge release."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import resampy
from scipy.io import loadmat

from ecg_cast.data.stratification import stratify
from ecg_cast.paths import CONFIGS


SETTINGS = CONFIGS / "benchmarks/data"
DATASETS = json.loads((SETTINGS / "challenge.json").read_text())
NATIVE_HZ, MODEL_HZ = 500, 250
NATIVE_CROP, MODEL_CROP = 1250, 625
LEADS = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")
GAIN = re.compile(r"([\d.]+)(?:\((-?\d+)\))?/mV", flags=re.IGNORECASE)
WORKBOOK_SHA256 = {
    "3a741e70b783f5ea0b70e5da6900fa9ef401ee0cb56f4460724cb244844aea40",
    "efcaacecb9984715320d3b6df9b10d7c4fe290f63b423a7cba7a62502f067cdc",
}


def select_checksums(spec, official):
    prefix = f"training/{spec['release_directory']}/"
    entries = {}
    for line in official.read_text().splitlines():
        if not line.strip():
            continue
        value, name = line.split(maxsplit=1)
        if name.startswith(prefix) and name.endswith((".hea", ".mat")):
            if name in entries or ".." in PurePosixPath(name).parts:
                raise ValueError("Duplicate or invalid path in the release checksum index")
            entries[name] = value
    staged = "".join(f"{entries[name]}{' ' * spec['checksum_spaces']}{name}\n" for name in sorted(entries)).encode()
    if len(entries) != 2 * spec["source_records"] or hashlib.sha256(staged).hexdigest() != spec["checksum_sha256"]:
        raise ValueError(f"The public checksum index does not match the archived {spec['name']} release")
    return entries, staged


@dataclass
class Record:
    header: PurePosixPath
    signal: PurePosixPath
    length: int
    labels: list[str]
    channels: list[int]
    gains: list[float]
    baselines: list[int]


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def diagnosis_mapping(workbook, spec):
    if file_sha256(workbook) not in WORKBOOK_SHA256:
        raise ValueError("Challenge diagnosis workbook differs from the paper inputs")
    columns = ["SNOMED code", "Diagnosis in the dataset"]
    labels = pd.read_excel(workbook, sheet_name=spec["workbook_sheet"], usecols=columns)
    labels = labels.loc[:, columns].dropna()
    labels["SNOMED code"] = labels["SNOMED code"].astype(np.int64)
    labels = labels.drop_duplicates("SNOMED code")
    mapping_csv = labels.to_csv(index=False, lineterminator="\n").encode()
    if hashlib.sha256(mapping_csv).hexdigest() != spec["mapping_sha256"]:
        raise ValueError("Challenge diagnosis mapping differs from the paper inputs")
    mapping = {str(code): label for code, label in labels.itertuples(index=False, name=None)}
    mapping.update(spec["label_overrides"])
    return mapping


def read_checked(root, member, checksums):
    source = (root / member).read_bytes()
    if hashlib.sha256(source).hexdigest() != checksums[str(member)]:
        raise ValueError(f"PhysioNet release SHA256 mismatch for {member}")
    return source


def read_header(member, text, label_mapping, signal_aliases):
    lines = text.decode("latin-1").splitlines()
    name, nchannels, hz, length = lines[0].split()[:4]
    if name != member.stem or (int(nchannels), int(hz)) != (len(LEADS), NATIVE_HZ):
        raise ValueError(f"Unexpected native format in {member}")
    entries = [line.split() for line in lines[1:13]]
    source_leads = [entry[-1].lower() for entry in entries]
    signal_name = signal_aliases.get(name, member.with_suffix(".mat").name)
    if set(source_leads) != set(LEADS) or any(entry[0] != signal_name for entry in entries):
        raise ValueError(f"Unexpected lead layout in {member}")
    gains = []
    baselines = []
    for entry in entries:
        gain = GAIN.fullmatch(entry[2])
        if gain is None or float(gain.group(1)) <= 0:
            raise ValueError(f"Unsupported lead calibration in {member}: {entry[2]}")
        gains.append(float(gain.group(1)))
        baselines.append(int(gain.group(2)) if gain.group(2) is not None else int(entry[4]))
    diagnosis = []
    for line in lines[13:]:
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            if key.strip() == "Dx":
                diagnosis.append(value.strip())
    if len(diagnosis) != 1 or not diagnosis[0]:
        raise ValueError(f"Missing diagnosis header in {member}")
    labels = [label_mapping[str(int(code))] for code in diagnosis[0].split(",")]
    return Record(member, member.with_name(signal_name), int(length), labels, [source_leads.index(lead) for lead in LEADS],
                  gains, baselines)


def digital_samples(data, record):
    samples = loadmat(BytesIO(data), variable_names=["val"])["val"]
    if samples.shape != (len(LEADS), record.length) or (samples == -32768).any() or not np.isfinite(samples).all():
        raise ValueError(f"Invalid or missing native samples in {record.header}")
    return samples.T


def physical_samples(data, record):
    samples = digital_samples(data, record)
    calibrated = ((samples.astype(np.float64) - record.baselines) / record.gains).astype(np.float32)
    return calibrated[:, record.channels]


def write_processed(prepared, records, classes, folds, root, checksums):
    lengths = np.array([record.length for record in records], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths)]
    windows = lengths // NATIVE_CROP
    splits = {
        "train": np.flatnonzero(folds < 8),
        "validation": np.flatnonzero(folds == 8),
        "test": np.flatnonzero(folds == 9),
    }
    binary = np.array([[name in record.labels for name in classes] for record in records], dtype=np.float32)
    signals = np.lib.format.open_memmap(
        prepared / "signals.npy", mode="w+", dtype=np.float32, shape=(int(offsets[-1]), len(LEADS)))
    caches = {
        split: np.lib.format.open_memmap(
            prepared / f"{split}_crops.npy", mode="w+", dtype=np.float32,
            shape=(int(windows[splits[split]].sum()), MODEL_CROP, len(LEADS)))
        for split in ("validation", "test")
    }
    written = dict.fromkeys(caches, 0)
    for index, record in enumerate(records):
        raw = read_checked(root, record.signal, checksums)
        values = physical_samples(raw, record)
        signals[offsets[index]:offsets[index + 1]] = values
        split = "test" if folds[index] == 9 else "validation" if folds[index] == 8 else "train"
        if split in caches:
            count = int(windows[index])
            crop = values[:count * NATIVE_CROP].reshape(count, NATIVE_CROP, len(LEADS))
            converted = resampy.resample(crop, NATIVE_HZ, MODEL_HZ, axis=1)
            if not np.isfinite(converted).all() or converted.shape != (count, MODEL_CROP, len(LEADS)):
                raise ValueError(f"Invalid evaluation crop for {record.header}")
            begin = written[split]
            caches[split][begin:begin + count] = converted
            written[split] += count
        if (index + 1) % 2000 == 0 or index + 1 == len(records):
            print(f"Prepared {index + 1}/{len(records)} records", flush=True)

    for split, cache in caches.items():
        assert written[split] == len(cache)
        cache.flush()
    signals.flush()
    np.save(prepared / "targets.npy", binary, allow_pickle=False)
    np.savez(prepared / "splits.npz", **splits)
    (prepared / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
    with (prepared / "records.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("record_id", "strat_fold", "offset500", "length500"))
        writer.writerows((record.header.stem, folds[i], offsets[i], record.length) for i, record in enumerate(records))
    return splits, binary, written


def prepare(task, raw, checksum_index, upstream, output):
    spec = DATASETS[task]
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    checksums, _ = select_checksums(spec, checksum_index)
    if any(not re.fullmatch(spec["file_pattern"], name) for name in checksums):
        raise ValueError("Unexpected recording filename in the official checksum index")
    label_mapping = diagnosis_mapping(upstream / "Label mappings 2021.xlsx", spec)
    headers = sorted((PurePosixPath(path) for path in checksums if path.endswith(".hea")), key=lambda path: path.stem)
    if len(headers) != spec["source_records"] or len({path.stem for path in headers}) != len(headers):
        raise ValueError("Official checksum index does not identify the expected header set")
    records, unreadable, used_signals = [], [], set()
    for path in headers:
        record = read_header(path, read_checked(raw, path, checksums), label_mapping, spec["signal_aliases"])
        if record.signal in used_signals:
            raise ValueError(f"Multiple headers refer to {record.signal}")
        used_signals.add(record.signal)
        source = read_checked(raw, record.signal, checksums)
        try:
            digital_samples(source, record)
        except (ValueError, KeyError, IndexError, OSError):
            unreadable.append(path.stem)
        else:
            records.append(record)
    for name in checksums:
        if name.endswith(".mat") and PurePosixPath(name) not in used_signals:
            read_checked(raw, PurePosixPath(name), checksums)

    diagnosed = [record.labels for record in records]
    counts = Counter(label for labels in diagnosed for label in labels)
    classes = sorted(label for label, count in counts.items() if count >= 10)
    keep = np.array([record.length >= spec["minimum_samples"] for record in records])
    if spec["reject_short_records"] and not keep.all():
        raise ValueError("A valid recording is shorter than one benchmark crop")
    label_set = set(classes)
    positive_count = sum(bool(label_set.intersection(record.labels))
                         for record, selected in zip(records, keep) if selected)
    checked_count = positive_count if spec["count_positive_only"] else int(keep.sum())
    if checked_count != spec["expected_count"] or len(classes) != spec["targets"]:
        raise ValueError(f"Prepared cohort and vocabulary differ for {spec['name']}")
    # The study used all original diagnoses for the split before the length floor.
    partitions = stratify(diagnosed, sorted(counts), [0.1] * 10, random_seed=0)
    folds = np.full(len(records), -1, dtype=np.int64)
    for fold, rows in enumerate(partitions):
        folds[rows] = fold
    if np.any(folds < 0):
        raise ValueError("The released stratifier omitted valid recordings")
    records = [record for record, selected in zip(records, keep) if selected]
    folds = folds[keep]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{task}-prepare-", dir=output.parent) as directory:
        prepared = Path(directory) / "processed"
        prepared.mkdir()
        splits, targets, windows = write_processed(prepared, records, classes, folds, raw, checksums)
        receipt = {
            "dataset": task, "release": spec["release_directory"],
            "release_checksum_sha256": spec["checksum_sha256"],
            "mapping_sha256": spec["mapping_sha256"], "native_sample_rate": NATIVE_HZ,
            "model_sample_rate": MODEL_HZ, "minimum_record_samples": spec["minimum_samples"],
            "record_order": "lexicographic record identifier", "normalization": "none",
            "signal_unit": "mV", "leads": list(LEADS), "unreadable_record_ids": unreadable,
            "split_seed": 0, "split_folds": {"train": list(range(8)), "validation": [8], "test": [9]},
            "record_counts": {name: len(rows) for name, rows in splits.items()}, "eval_crop_counts": windows,
            "positive_counts": {name: {label: int(targets[rows, index].sum())
                for index, label in enumerate(classes)} for name, rows in splits.items()},
            "sha256": {path.name: file_sha256(path) for path in sorted(prepared.iterdir())},
        }
        (prepared / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
        prepared.rename(output)
    print(f"Prepared {spec['name']} data at {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DATASETS)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--checksums", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare(args.task, args.raw_root.resolve(), args.checksums.resolve(), args.upstream.resolve(), args.output.resolve())
