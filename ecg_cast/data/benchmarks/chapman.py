"""Prepare the original Chapman cohort and replay the Reality Check folds."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ecg_cast.data.resampling import resample_batch_250
from ecg_cast.data.stratification import stratify


SOURCE = "https://figshare.com/collections/ChapmanECG/4560497/2"
PAPER = "https://arxiv.org/html/2509.25095v2"
REPOSITORY = (
    "https://github.com/AI4HealthUOL/ecg-fm-benchmarking/"
    "blob/238409835ef55358a10bbc3459dfa9aaa91ad5e5/"
)
FIGSHARE_FILES = {
    "ECGData.zip": (754_581_129, "2bf32d649e30c5648ba4a5938a1398f8"),
    "Diagnostics.xlsx": (975_796, "f9795256cd8590f8b22f2f8f6762d89e"),
}
RECORD_COUNT = 10_646
FOLD_COUNTS = (1065, 1065, 1063, 1065, 1066, 1066, 1065, 1065, 1062, 1064)
NATIVE_HZ, MODEL_HZ = 500, 250
NATIVE_LENGTH, NATIVE_CROP, MODEL_CROP = 5000, 1250, 625
LEADS = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def check_archive_sources(raw):
    files = {}
    for name, (expected_size, expected_md5) in FIGSHARE_FILES.items():
        source = raw / name
        if source.stat().st_size != expected_size or digest(source, "md5") != expected_md5:
            raise ValueError(f"Figshare source checksum mismatch for {name}")
        files[name] = {"size": expected_size, "md5": expected_md5, "sha256": digest(source)}
    return {"waveform_ids": RECORD_COUNT, "files": files}


def read_labels(workbook):
    table = pd.read_excel(workbook, usecols=["FileName", "Beat", "Rhythm"])
    if (len(table) != RECORD_COUNT or table["FileName"].nunique() != RECORD_COUNT
            or table.isna().any().any()):
        raise ValueError("Expected one complete and unique workbook row per Chapman recording")
    record_ids = table["FileName"].tolist()
    rhythms = [text.split(" ") for text in table["Rhythm"]]
    beats = [[] if text == "NONE" else text.split(" ") for text in table["Beat"]]
    labels = [beat + rhythm for beat, rhythm in zip(beats, rhythms)]
    counts = Counter(label for record in labels for label in record)
    rhythm_counts = Counter(label for record in rhythms for label in record)
    classes = sorted(name for name, count in counts.items() if count >= 10)
    rhythm_classes = sorted(name for name, count in rhythm_counts.items() if count >= 10)
    if len(classes) != 42 or len(rhythm_classes) != 9 or not set(rhythm_classes) < set(classes):
        raise ValueError("Chapman workbook did not reproduce the 42 full and 9 rhythm labels")
    targets = np.array([[label in record for label in classes] for record in labels], dtype=np.float32)
    partitions = stratify(labels, sorted(counts), [0.1] * 10, random_seed=0)
    if tuple(map(len, partitions)) != FOLD_COUNTS:
        raise ValueError("Released stratifier did not reproduce the expected fold sizes")
    folds = np.full(RECORD_COUNT, -1, dtype=np.int64)
    for fold, rows in enumerate(partitions):
        folds[rows] = fold
    if np.any(folds < 0):
        raise ValueError("Released stratifier omitted Chapman records")
    return record_ids, folds, classes, rhythm_classes, targets, counts


def archive_members(archive, record_ids):
    members = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.parent.name == "ECGData" and path.suffix == ".csv" and path.stem in record_ids:
            if path.stem in members:
                raise ValueError(f"Multiple waveform files for {path.stem}")
            members[path.stem] = member
    if set(members) != record_ids:
        raise ValueError(f"Original ECGData.zip is missing {len(record_ids - members.keys())} ECGs")
    return members


def read_signal(archive, member):
    with archive.open(member) as source:
        table = pd.read_csv(source)
    leads = [name.lower() for name in table.columns]
    if table.shape != (NATIVE_LENGTH, len(LEADS)) or set(leads) != set(LEADS):
        raise ValueError(f"Unexpected lead layout or length in {member.filename}")
    values = table.to_numpy(dtype=np.float64)[:, [leads.index(lead) for lead in LEADS]]
    # The released Chapman loader reads microvolts and converts to millivolts.
    values = (values * 0.001).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite waveform values in {member.filename}")
    return values


def write_waveforms(archive_path, prepared, record_ids, splits):
    signals = np.lib.format.open_memmap(
        prepared / "signals.npy", mode="w+", dtype=np.float32,
        shape=(len(record_ids) * NATIVE_LENGTH, len(LEADS)),
    ).reshape(len(record_ids), NATIVE_LENGTH, len(LEADS))
    with ZipFile(archive_path) as archive:
        members = archive_members(archive, set(record_ids))
        for row, record in enumerate(record_ids, 1):
            signals[row - 1] = read_signal(archive, members[record])
            if row % 1000 == 0 or row == len(record_ids):
                print(f"Decoded {row}/{len(record_ids)} native Chapman ECGs", flush=True)

    signals.flush()
    crop_count = NATIVE_LENGTH // NATIVE_CROP
    for split in ("validation", "test"):
        rows = splits[split]
        windows = np.lib.format.open_memmap(
            prepared / f"{split}_crops.npy", mode="w+", dtype=np.float32,
            shape=(len(rows) * crop_count, MODEL_CROP, len(LEADS)),
        )
        for first in range(0, len(rows), 16):
            selected = rows[first:first + 16]
            end = first + len(selected)
            native = signals[selected].reshape(-1, NATIVE_CROP, len(LEADS))
            windows[first * crop_count:end * crop_count] = resample_batch_250(native).transpose(0, 2, 1)
        windows.flush()


def prepare(raw, output):
    if output.exists():
        raise FileExistsError(f"Prepared data already exists at {output}")
    acquisition = check_archive_sources(raw)
    record_ids, folds, classes, rhythm_classes, targets, counts = read_labels(raw / "Diagnostics.xlsx")
    splits = {
        "train": np.flatnonzero(folds < 8),
        "validation": np.flatnonzero(folds == 8),
        "test": np.flatnonzero(folds == 9),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".chapman-prepare-", dir=output.parent) as work:
        prepared = Path(work) / "processed"
        prepared.mkdir()
        write_waveforms(raw / "ECGData.zip", prepared, record_ids, splits)
        np.save(prepared / "targets.npy", targets, allow_pickle=False)
        np.savez(prepared / "splits.npz", **splits)
        (prepared / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
        (prepared / "rhythm_classes.json").write_text(json.dumps(rhythm_classes, indent=2) + "\n")
        with (prepared / "records.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("record_id", "strat_fold", "offset500", "length500"))
            writer.writerows((record, folds[i], i * NATIVE_LENGTH, NATIVE_LENGTH)
                             for i, record in enumerate(record_ids))
        crop_count = NATIVE_LENGTH // NATIVE_CROP
        report = {
            "source": SOURCE,
            "source_acquisition": acquisition,
            "paper": PAPER,
            "official_preparation_code": REPOSITORY + "code/clinical_ts/utils/ecg_utils.py#L651-L716",
            "preparation_script_sha256": digest(Path(__file__).resolve()),

            "record_order": "Original row order in Diagnostics.xlsx",
            "native_sample_rate": NATIVE_HZ,
            "model_sample_rate": MODEL_HZ,
            "leads": list(LEADS),
            "signal_unit": "mV",
            "normalization": "none",
            "source_record_count": len(record_ids),
            "paper_reported_record_count": RECORD_COUNT,
            "effective_positive_records": int(targets.any(axis=1).sum()),
            "label_counts": dict(sorted(counts.items())),
            "label_count_rule": "Keep diagnoses with at least 10 occurrences",
            "split_seed": 0,
            "split_unit": "One recording per patient",
            "patient_identifiers_available": False,
            "split_folds": {"train": list(range(8)), "validation": [8], "test": [9]},
            "record_counts": {name: len(rows) for name, rows in splits.items()},
            "eval_crop_counts": {name: len(splits[name]) * crop_count for name in ("validation", "test")},
            "positive_counts": {
                name: {label: int(targets[rows, index].sum()) for index, label in enumerate(classes)}
                for name, rows in splits.items()
            },
            "rhythm_head_indices": [classes.index(label) for label in rhythm_classes],
            "sha256": {file.name: digest(file) for file in sorted(prepared.iterdir())},
        }
        (prepared / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        prepared.rename(output)
    print(f"Prepared Chapman data at {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    prepare(args.raw_root, args.output)
