"""Prepare public SPH waveforms and reconstruct the released Reality Check folds."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ecg_cast.data.resampling import resample_batch_250
from ecg_cast.data.stratification import stratify


SOURCE = "https://springernature.figshare.com/collections/5779802/1"
PAPER = "https://arxiv.org/html/2509.25095v2"
REPOSITORY = (
    "https://github.com/AI4HealthUOL/ecg-fm-benchmarking/"
    "blob/238409835ef55358a10bbc3459dfa9aaa91ad5e5/"
)
SOURCE_FILES = {
    "metadata.csv": (999_219, "8ef8e8789059a585c89c5302c7891909"),
    "code.csv": (1_839, "9fafec6cc6e1ef8117e2964116654d05"),
    "records.tar.gz": (2_281_799_680, "0beef976f54cf0a95fac9f45bb157950"),
}
LEADS = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")
NATIVE_HZ, MODEL_HZ = 500, 250
NATIVE_CROP, MODEL_CROP = 1250, 625
RECORD_COUNT, PATIENT_COUNT = 25_770, 24_666
SPLIT_RECORD_COUNTS = (20_616, 2_577, 2_577)
SPLIT_PATIENT_COUNTS = (19_737, 2_469, 2_460)
SPLIT_FOLDS = {"train": range(8), "validation": (8,), "test": (9,)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sources(raw):
    verified = {}
    for name, (expected_size, expected_md5) in SOURCE_FILES.items():
        source = raw / name
        if source.stat().st_size != expected_size:
            raise ValueError(f"Wrong byte count for the Figshare file {name}")
        md5, sha = hashlib.md5(), hashlib.sha256()
        with source.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                md5.update(block)
                sha.update(block)
        if md5.hexdigest() != expected_md5:
            raise ValueError(f"Published Figshare checksum mismatch for {name}")
        verified[name] = {"size": expected_size, "md5": expected_md5, "sha256": sha.hexdigest()}
    return verified


def read_labels(metadata_path):
    table = pd.read_csv(metadata_path)
    if tuple(table.columns) != ("ECG_ID", "AHA_Code", "Patient_ID", "Age", "Sex", "N", "Date"):
        raise ValueError("Unexpected SPH metadata columns")
    if (len(table) != RECORD_COUNT or table.ECG_ID.nunique() != RECORD_COUNT
            or table.Patient_ID.nunique() != PATIENT_COUNT or table.isna().any().any()):
        raise ValueError("SPH metadata did not reproduce the published cohort")

    full_labels = table.AHA_Code.str.split(";").tolist()
    primary_labels = [[code.split("+")[0] for code in codes] for codes in full_labels]
    primary_counts = Counter(code for codes in primary_labels for code in codes)
    classes = sorted(code for code, count in primary_counts.items() if count >= 10)
    if len(classes) != 35:
        raise ValueError("Released SPH target filter did not yield 35 primary labels")
    targets = np.array([[code in codes for code in classes] for codes in primary_labels], dtype=np.float32)

    full_classes = sorted({code for codes in full_labels for code in codes})
    full_index = {code: i for i, code in enumerate(full_classes)}
    n_classes = len(full_classes)
    sex_labels = np.where(table.Sex == "M", n_classes + 1, n_classes + 2)
    age_labels = n_classes + 3 + np.searchsorted([20, 40, 60, 80], table.Age, side="right")
    table["stratification_labels"] = [
        [full_index[code] for code in codes] + [n_classes, int(sex), int(age)]
        for codes, sex, age in zip(full_labels, sex_labels, age_labels)
    ]
    patients = table.groupby("Patient_ID", sort=True)["stratification_labels"].agg(list)
    patient_labels = [np.concatenate(records) for records in patients]
    partitions = stratify(patient_labels, range(n_classes + 8), [0.1] * 10,
                          samples_per_group=patients.map(len).tolist(), random_seed=0)
    patient_ids = patients.index.to_numpy()
    patient_folds = {patient_ids[i]: fold for fold, rows in enumerate(partitions) for i in rows}
    folds = table.Patient_ID.map(patient_folds)
    if folds.isna().any() or folds.value_counts().sort_index().tolist() != [2_577] * 10:
        raise ValueError("SPH patient stratification did not replay the released fold sizes")

    lengths = table.N.to_numpy(dtype=np.int64)
    if lengths.min() != 5_000 or lengths.max() != 28_000 or lengths.sum() != 140_554_500:
        raise ValueError("Unexpected SPH total duration or record-length range")
    records = pd.DataFrame({
        "record_id": table.ECG_ID,
        "patient_id": table.Patient_ID,
        "strat_fold": folds,
        "offset500": np.r_[0, np.cumsum(lengths[:-1])],
        "length500": lengths,
    })
    splits = {split: np.flatnonzero(folds.isin(numbers)) for split, numbers in SPLIT_FOLDS.items()}
    record_counts = tuple(map(len, splits.values()))
    patient_counts = tuple(records.patient_id.iloc[rows].nunique() for rows in splits.values())
    if record_counts != SPLIT_RECORD_COUNTS or patient_counts != SPLIT_PATIENT_COUNTS:
        raise ValueError(f"Unexpected SPH split sizes. Records {record_counts}; patients {patient_counts}")
    return records, classes, targets, splits, primary_counts


def write_waveforms(archive_path, prepared, records, splits):
    import h5py

    lengths = records.length500.to_numpy()
    offsets = records.offset500.to_numpy()
    signals = np.lib.format.open_memmap(
        prepared / "signals.npy", mode="w+", dtype=np.float32, shape=(int(lengths.sum()), len(LEADS)),
    )
    row_lookup = {record: i for i, record in enumerate(records.record_id)}
    # The public records.tar.gz is a plain tar. Streaming also avoids creating thousands of files.
    with tarfile.open(archive_path, mode="r|*") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix != ".h5":
                continue
            try:
                row = row_lookup.pop(path.stem)
            except KeyError as error:
                raise ValueError(f"Unknown or duplicate SPH waveform {member.name}") from error
            with archive.extractfile(member) as stream:
                with h5py.File(BytesIO(stream.read()), "r") as file:
                    ecg = file["ecg"]
                    if ecg.shape != (len(LEADS), lengths[row]) or ecg.dtype != np.float16:
                        raise ValueError(f"Unexpected native SPH waveform shape or dtype in {member.name}")
                    samples = ecg[:].T.astype(np.float32)
            if not np.isfinite(samples).all():
                raise ValueError(f"Nonfinite SPH samples in {member.name}")
            # The SPH archive already stores millivolts in canonical 12-lead order.
            signals[offsets[row]:offsets[row] + lengths[row]] = samples
            count = len(records) - len(row_lookup)
            if count % 2500 == 0 or count == len(records):
                print(f"Decoded {count}/{len(records)} native SPH ECGs", flush=True)
    if row_lookup:
        raise ValueError(f"The official archive is missing {len(row_lookup)} expected ECGs")
    signals.flush()

    window_counts = lengths // NATIVE_CROP
    for split in ("validation", "test"):
        rows = splits[split]
        window_offsets = np.r_[0, np.cumsum(window_counts[rows])]
        windows = np.lib.format.open_memmap(
            prepared / f"{split}_crops.npy", mode="w+", dtype=np.float32,
            shape=(int(window_offsets[-1]), MODEL_CROP, len(LEADS)),
        )
        for first in range(0, len(rows), 16):
            selected = rows[first:first + 16]
            native = np.concatenate([
                signals[offsets[row]:offsets[row] + window_counts[row] * NATIVE_CROP]
                for row in selected
            ]).reshape(-1, NATIVE_CROP, len(LEADS))
            start, end = window_offsets[[first, first + len(selected)]]
            windows[start:end] = resample_batch_250(native).transpose(0, 2, 1)
        windows.flush()
        print(f"Prepared {len(windows)} {split} windows", flush=True)
    return {split: int(window_counts[splits[split]].sum()) for split in ("validation", "test")}


def prepare(raw, output):
    if output.exists():
        raise FileExistsError(f"Prepared data already exists at {output}")
    validated = verify_sources(raw)
    records, classes, targets, splits, counts = read_labels(raw / "metadata.csv")
    codebook = pd.read_csv(raw / "code.csv", dtype={"Code": str}).set_index("Code").Description

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sph-prepare-", dir=output.parent) as work:
        prepared = Path(work) / "processed"
        prepared.mkdir()
        eval_counts = write_waveforms(raw / "records.tar.gz", prepared, records, splits)
        np.save(prepared / "targets.npy", targets, allow_pickle=False)
        np.savez(prepared / "splits.npz", **splits)
        (prepared / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
        records.to_csv(prepared / "records.csv", index=False)
        fold_membership = records.loc[:, ["record_id", "patient_id", "strat_fold"]].to_csv(
            index=False, header=["ECG_ID", "Patient_ID", "fold"],
        )
        report = {
            "source": SOURCE,
            "source_acquisition": validated,
            "paper": PAPER,
            "official_preparation_code": REPOSITORY + "code/clinical_ts/utils/ecg_utils.py#L721-L796",
            "preparation_script_sha256": digest(Path(__file__).resolve()),

            "record_order": "Original row order in the official metadata.csv",
            "native_sample_rate": NATIVE_HZ,
            "model_sample_rate": MODEL_HZ,
            "leads": list(LEADS),
            "signal_unit": "mV",
            "normalization": "none",
            "source_record_count": len(records),
            "source_patient_count": int(records.patient_id.nunique()),
            "effective_positive_records": int(targets.any(axis=1).sum()),
            "label_counts": dict(sorted(counts.items())),
            "label_count_rule": "Keep primary AHA codes appearing at least 10 times across the dataset",
            "class_descriptions": {code: codebook[code] for code in classes},
            "split_seed": 0,
            "split_unit": "Sorted patient IDs, unfiltered full AHA labels, age/sex, and ECG counts",
            "patient_identifiers_available": True,
            "split_folds": {split: list(folds) for split, folds in SPLIT_FOLDS.items()},
            "fold_membership_sha256": hashlib.sha256(fold_membership.encode()).hexdigest(),
            "record_counts": {split: len(rows) for split, rows in splits.items()},
            "patient_counts": {split: int(records.patient_id.iloc[rows].nunique()) for split, rows in splits.items()},
            "eval_crop_counts": eval_counts,
            "positive_counts": {
                split: {label: int(targets[rows, index].sum()) for index, label in enumerate(classes)}
                for split, rows in splits.items()
            },
            "sha256": {file.name: digest(file) for file in sorted(prepared.iterdir())},
        }
        (prepared / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
        prepared.rename(output)
    print(f"Prepared SPH data at {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    prepare(args.raw_root, args.output)
