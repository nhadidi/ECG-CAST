"""Prepare the ordered, patient-disjoint MIMIC ECG cohort and its labels."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ecg_cast.labels import (
    FINDINGS,
    REPORT_FIELDS,
    STATES,
    extract_report_fields,
    targets_and_observed,
    training_targets,
)
from ecg_cast.paths import ROOT


LABEL_VERSION = "machine_report_findings"
# These exact bytes namespace the patient hash and fix membership in the paper splits.
PATIENT_SPLIT_NAMESPACE = "mimic-iv-ecg-pretrain-draft-20261201"
SPLIT_COUNTS = {"train": 709587, "validation": 40271, "test": 39101}
IDENTIFIERS = ["study_id", "subject_id", "path"]
FINGERPRINTS = ROOT / "configs/pretraining/mimic-inputs.sha256"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def patient_partitions(subjects):
    patients, codes = np.unique(subjects, return_inverse=True)
    folds = np.fromiter((
        int.from_bytes(hashlib.blake2b(
            f"{PATIENT_SPLIT_NAMESPACE}:{int(patient)}".encode(), digest_size=8
        ).digest(), "little") % 20
        for patient in patients
    ), dtype=np.int8, count=len(patients))
    return np.where(folds[codes] < 18, "train", np.where(folds[codes] == 18, "validation", "test"))


def eligible_waveforms(record_list, waveform_qc):
    records = pd.read_csv(record_list, usecols=IDENTIFIERS)
    quality = pd.read_csv(waveform_qc, usecols=IDENTIFIERS + [
        "qc_status", "n_leads", "sampling_hz", "n_samples", "missing_samples",
    ])
    if not records.study_id.is_unique or not records.path.is_unique or len(records) != len(quality):
        raise ValueError("Expected unique ECGs and waveform QC for every recording")
    merged = records.merge(quality, on=IDENTIFIERS, how="inner", validate="one_to_one")
    if len(merged) != len(records):
        raise ValueError("Record IDs and waveform QC do not align")
    eligible = (
        merged.qc_status.eq("ok")
        & merged.n_leads.eq(12)
        & merged.sampling_hz.eq(500)
        & merged.n_samples.eq(5000)
        & merged.missing_samples.eq(0)
    )
    return merged.loc[eligible, IDENTIFIERS].sort_values("path").reset_index(drop=True), records


def read_reports(path, records, release_records):
    reports = pd.read_csv(path, usecols=["study_id", "subject_id", *REPORT_FIELDS], keep_default_na=False)
    if not reports.study_id.is_unique or not reports.study_id.isin(release_records.study_id).all():
        raise ValueError("Unexpected duplicate or unknown ECG report IDs")
    return records[["study_id", "subject_id"]].merge(
        reports, on=["study_id", "subject_id"], how="left", validate="one_to_one", sort=False,
    )[list(REPORT_FIELDS)].fillna("")


def build_labels(raw, waveform_qc, output, *, expected_counts=SPLIT_COUNTS, fingerprints=FINGERPRINTS):
    """Rebuild the label artifacts from released metadata and technical waveform QC."""
    if output.exists():
        if fingerprints is None:
            raise FileExistsError(output)
        verify_training_files(output, fingerprints)
        return
    candidates, all_records = eligible_waveforms(raw / "record_list.csv", waveform_qc)
    source = raw / "machine_measurements.csv"
    reports = read_reports(source, candidates, all_records)

    states = []
    has_report = []
    annotations = []
    for start in range(0, len(candidates), 32768):
        batch = reports.iloc[start:start + 32768].to_numpy()
        decoded, present, flags = extract_report_fields(batch)
        states.append(decoded)
        has_report.append(present)
        annotations.append(flags)

    reported = np.concatenate(has_report)
    records = candidates.loc[reported].copy()
    records["split"] = patient_partitions(records.subject_id.to_numpy())
    splits = {split: np.flatnonzero(records.split.eq(split).to_numpy()) for split in SPLIT_COUNTS}
    counts = {name: {"records": len(rows), "patients": int(records.iloc[rows].subject_id.nunique())}
              for name, rows in splits.items()}
    if {name: value["records"] for name, value in counts.items()} != expected_counts:
        raise ValueError("The rebuilt ECG cohort differs from the required split counts")

    candidate_states = np.concatenate(states, axis=0)[reported]
    retained = training_targets(candidate_states, splits["train"])
    vocabulary = [FINDINGS[index].name for index in retained]
    selected_states = candidate_states[:, retained]
    targets, observed = targets_and_observed(selected_states)
    flags = {name: np.concatenate([batch[name] for batch in annotations])[reported]
             for name in annotations[0]}

    if fingerprints is not None and len(vocabulary) != 86:
        raise ValueError("Machine report vocabulary does not match the paper")
    current = [finding.name for finding in FINDINGS if finding.role == "current_finding"]
    excluded = [name for name in current if name not in vocabulary]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".labels-", dir=output.parent) as path:
        staged = Path(path)
        records[IDENTIFIERS + ["split"]].to_csv(staged / "records.csv", index=False)
        np.savez(staged / "splits.npz", **splits)
        write_json(staged / "classes.json", vocabulary)
        np.save(staged / "states.npy", selected_states, allow_pickle=False)
        np.save(staged / "targets.npy", targets, allow_pickle=False)
        np.save(staged / "observed.npy", observed, allow_pickle=False)
        np.savez_compressed(staged / "report_annotations.npz", **flags)
        write_json(staged / "preparation.json", {
            "dataset": "MIMIC-IV-ECG 1.0",
            "label_version": LABEL_VERSION,
            "full": counts,
            "cohort_sha256": file_digest(staged / "records.csv"),
            "split_sha256": file_digest(staged / "splits.npz"),
            "machine_measurements_sha256": file_digest(source),
            "num_classes": len(vocabulary),
            "candidate_current_findings": len(current),
            "excluded_zero_train_positive": excluded,
            "state_codes": STATES,
        })
        if fingerprints is not None:
            verify_training_files(staged, fingerprints)
        (staged / "SHA256SUMS").write_text("".join(
            f"{file_digest(file)}  {file.name}\n" for file in sorted(staged.iterdir())
        ))
        staged.rename(output)
    print(json.dumps({"records": len(records), "splits": counts, "classes": len(vocabulary)}), flush=True)


def verify_training_files(labels, fingerprints=FINGERPRINTS):
    for line in fingerprints.read_text().splitlines():
        expected, name = line.split()
        if file_digest(labels / name) != expected:
            raise ValueError(f"Rebuilt MIMIC file differs from the paper input: {name}")
