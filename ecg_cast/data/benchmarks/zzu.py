"""Prepare the Reality Check ZZU pECG cohort at its native sampling rate."""

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
from tqdm import tqdm

from ecg_cast.data.stratification import stratify


LEADS = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")
METADATA_HASHES = {
    "AttributesDictionary.csv": "ffbbb7ebd8ad4425b3a859739eb65eb1",
    "DiseaseCode.csv": "0bff597c23397c0d05a937fe09807ad4",
    "ECGCode.csv": "7612c5af0e01e052eb85792c5e362f12",
}
PREPARATION_SOURCE = (
    "https://github.com/AI4HealthUOL/ecg-fm-benchmarking/"
    "blob/238409835ef55358a10bbc3459dfa9aaa91ad5e5/"
    "code/clinical_ts/utils/ecg_utils.py#L984-L1105"
)


def parse_codes(value):
    if pd.isna(value) or value == "Null":
        return []
    return [part.strip().replace("'", "") for part in str(value).split(";") if part.strip()]


def read_metadata(raw):
    tables = {}
    for filename, expected in METADATA_HASHES.items():
        path = raw / filename
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "md5").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Figshare metadata checksum mismatch for {filename}")
        tables[filename] = pd.read_csv(path).rename(columns=str.lower)

    attributes = tables["AttributesDictionary.csv"]
    twelve = attributes.loc[attributes["lead"] == 12].copy()
    if len(twelve) != 12_334:
        raise RuntimeError(f"Expected 12,334 twelve-lead records, found {len(twelve)}")
    code_table = tables["ECGCode.csv"]
    aha_names = {}
    for _, row in code_table.iterrows():
        code = str(row["aha(category&code)"]).strip()
        if code not in {"N/A", "nan"}:
            aha_names[code] = str(row["description"]).strip()
    aha_diagnoses = [
        [aha_names[code] for code in parse_codes(value) if code in aha_names]
        for value in twelve["aha_code"]
    ]
    counts = Counter(label for labels in aha_diagnoses for label in labels)
    classes = sorted(label for label, count in counts.items() if count >= 10)
    if len(classes) != 58:
        raise RuntimeError(f"Expected 58 AHA ECG statements, found {len(classes)}")
    class_index = {name: index for index, name in enumerate(classes)}

    disease_codes = {}
    for _, row in tables["DiseaseCode.csv"].iterrows():
        for code in str(row["icd-10 code"]).split(";"):
            if code.strip():
                disease_codes[code.strip()] = row["disease category"]
    disease_categories = [
        [disease_codes[code] for code in parse_codes(value) if code in disease_codes]
        for value in twelve["icd-10 code"]
    ]
    disease_counts = Counter(label for labels in disease_categories for label in labels)
    selected_diseases = sorted(label for label, count in disease_counts.items() if count >= 10)
    disease_index = {name: index for index, name in enumerate(selected_diseases)}
    count = len(selected_diseases)
    gender = twelve["gender"].str.replace("'", "").str.lower().map({"male": 1, "female": 0})
    age = twelve["age"].str.replace("d", "").astype(int)
    age_category = np.searchsorted([365, 365 * 5, 365 * 12, 365 * 18], age, side="right")
    twelve["stratification_labels"] = [
        [disease_index[disease] for disease in diagnoses if disease in disease_index]
        + [count, count + (1 if sex == 1 else 2), count + 3 + years]
        for diagnoses, sex, years in zip(disease_categories, gender, age_category)
    ]
    patients = twelve.groupby("patient_id")["stratification_labels"].agg(list)
    partitions = stratify([np.concatenate(labels) for labels in patients],
                          range(count + 8), [0.1] * 10,
                          [len(labels) for labels in patients], random_seed=0)
    patient_folds = np.full(len(patients), -1, dtype=np.int8)
    for fold, rows in enumerate(partitions):
        patient_folds[rows] = fold
    if (patient_folds < 0).any():
        raise RuntimeError("The stratification algorithm left patients unassigned")
    twelve["strat_fold"] = twelve["patient_id"].map(dict(zip(patients.index, patient_folds)))
    twelve["aha_targets"] = [
        [class_index[label] for label in labels if label in class_index]
        for labels in aha_diagnoses
    ]

    eligible = twelve.loc[twelve["sampling_point"] >= 5000].reset_index(drop=True)
    records = eligible.rename(columns={
        "ecg_id": "record_id",
        "sampling_point": "length500",
    })[["record_id", "patient_id", "length500", "strat_fold"]].copy()
    if len(records) != 12_328 or records["patient_id"].nunique() != 10_350:
        raise RuntimeError("Prepared cohort dimensions do not match Reality Check Table 2")
    if records.isna().any().any() or not records["record_id"].is_unique:
        raise RuntimeError("Invalid record or patient metadata")
    lengths = records["length500"].to_numpy(dtype=np.int64)
    records["start500"] = lengths.cumsum() - lengths
    fold = records["strat_fold"].to_numpy(dtype=np.int64)
    splits = {
        "train": np.flatnonzero(fold < 8),
        "validation": np.flatnonzero(fold == 8),
        "test": np.flatnonzero(fold == 9),
    }
    patient_groups = [set(records.iloc[rows]["patient_id"]) for rows in splits.values()]
    if any(not group for group in patient_groups) or len(set.union(*patient_groups)) != sum(map(len, patient_groups)):
        raise RuntimeError("The train, validation and test patient groups must be disjoint")
    targets = np.zeros((len(records), len(classes)), dtype=np.float32)
    for index, indices in enumerate(eligible["aha_targets"]):
        targets[index, indices] = 1
    return records, targets, classes, splits, eligible["filename"].tolist()


def write_signals(waveforms, records, filenames, destination):
    import wfdb

    relative_names = [Path(name).with_suffix("") for name in filenames]
    if any(name.is_absolute() or ".." in name.parts for name in relative_names):
        raise RuntimeError("Waveform paths in the metadata must be relative")
    # The publisher places all WFDB members under a Child_ecg directory.
    nested = waveforms / "Child_ecg"
    if (nested / relative_names[0]).with_suffix(".hea").is_file():
        waveforms = nested

    lengths = records["length500"].to_numpy(dtype=np.int64)
    offsets = records["start500"].to_numpy(dtype=np.int64)
    signals = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=(int(lengths.sum()), len(LEADS)),
    )
    byte_count = 0
    for name, start, length in tqdm(
        zip(relative_names, offsets, lengths), total=len(relative_names), desc="Reading ZZU WFDB",
    ):
        values, header = wfdb.rdsamp(str(waveforms / name))
        labels = [lead.lower() for lead in header["sig_name"]]
        if header["fs"] != 500 or values.shape != (length, len(LEADS)) or set(labels) != set(LEADS):
            raise RuntimeError(f"Unexpected native signal format in {name}")
        if not np.isfinite(values).all():
            raise RuntimeError(f"Nonfinite waveform in {name}")
        signals[start : start + length] = values[:, [labels.index(lead) for lead in LEADS]]
        byte_count += int(length) * len(LEADS) * np.dtype(np.float32).itemsize
    signals.flush()
    return byte_count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--waveforms", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to replace existing preparation: {args.out}")
    records, targets, classes, splits, filenames = read_metadata(args.raw)
    summary = {
        "source": PREPARATION_SOURCE,
        "figshare_doi": "10.6084/m9.figshare.27078763.v1",
        "metadata_md5": METADATA_HASHES,
        "native_hz": 500,
        "records": len(records),
        "patients": int(records["patient_id"].nunique()),
        "targets": len(classes),
        "fold_seed": 0,
        "fold_assignment": "recreated using the released preprocessing algorithm",
        "split_records": {name: len(rows) for name, rows in splits.items()},
        "split_patients": {
            name: int(records.iloc[rows]["patient_id"].nunique()) for name, rows in splits.items()
        },
    }
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}-", dir=args.out.parent))
    try:
        records.to_csv(stage / "records.csv", index=False)
        np.save(stage / "targets.npy", targets)
        np.savez(stage / "splits.npz", **splits)
        (stage / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
        summary["signal_data_bytes"] = write_signals(args.waveforms, records, filenames, stage / "signals.npy")
        (stage / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
        os.rename(stage, args.out)
    except BaseException:
        shutil.rmtree(stage)
        raise
    print(f"Prepared {len(records)} records under {args.out}", flush=True)


if __name__ == "__main__":
    main()
