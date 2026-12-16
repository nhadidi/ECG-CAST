"""Technical waveform checks used to define the ECG-CAST pretraining cohort."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from itertools import islice

import numpy as np
import pandas as pd
import wfdb

from .pack import LEAD_ORDER


QC_FIELDS = (
    "study_id", "subject_id", "path", "qc_status", "error", "n_leads", "sampling_hz",
    "n_samples", "lead_order", "canonical_reorder", "gain", "units", "format",
    "missing_samples", "missing_fraction", "all_missing_leads", "flat_nonmissing_leads",
    "adc_endpoint_samples", "any_nonmissing_sample", "any_signal_present", "finite_nonmissing_raw_values",
)


def inspect(path):
    row = {"path": str(path), "qc_status": "ok"}
    try:
        header = wfdb.rdheader(str(path))
        names = header.sig_name
        canonical = set(names) == set(LEAD_ORDER) and len(names) == 12
        row.update(
            n_leads=header.n_sig, sampling_hz=header.fs, n_samples=header.sig_len,
            lead_order="|".join(names), gain="|".join(map(str, header.adc_gain)),
            units="|".join(header.units),
            canonical_reorder="|".join(str(names.index(name)) for name in LEAD_ORDER) if canonical else "",
            format="|".join(header.fmt),
        )
        files = set(header.file_name)
        if len(files) != 1 or set(header.fmt) != {"16"}:
            row["qc_status"] = "unsupported_layout"
            return row
        data = np.fromfile(path.parent / next(iter(files)), dtype="<i2")
        if data.size != header.n_sig * header.sig_len:
            row["qc_status"] = "data_length_mismatch"
            return row

        data = data.reshape(header.sig_len, header.n_sig)
        missing = data == -32768
        all_missing = missing.all(axis=0)
        maximum = np.where(missing, -32768, data).max(axis=0).astype(np.int32)
        minimum = np.where(missing, 32767, data).min(axis=0).astype(np.int32)
        row.update(
            missing_samples=int(missing.sum()), missing_fraction=float(missing.mean()),
            all_missing_leads=int(all_missing.sum()),
            flat_nonmissing_leads=int(((maximum == minimum) & ~all_missing).sum()),
            adc_endpoint_samples=int(((data == 32767) | (data == -32767)).sum()),
            any_nonmissing_sample=bool((~missing).any()),
            any_signal_present=bool(((maximum > minimum) & ~all_missing).any()),
            finite_nonmissing_raw_values=True,
        )
        if header.fs != 500 or header.sig_len != 5000 or not canonical:
            row["qc_status"] = "unexpected_header"
        if not row["any_signal_present"]:
            row["qc_status"] = "all_flat_or_missing"
    except Exception as error:
        row.update(qc_status="read_error", error=repr(error))
    return row


def write_quality_table(raw, destination):
    """Check waveform files in release row order, with bounded parallel reads."""
    if destination.exists():
        return
    records = pd.read_csv(raw / "record_list.csv", usecols=["study_id", "subject_id", "path"])
    partial = destination.with_name(destination.name + ".part")
    counts = Counter()

    def check(record):
        study, patient, path = record
        result = inspect(raw / path)
        return {**result, "study_id": int(study), "subject_id": int(patient), "path": path}

    with gzip.open(partial, "wt", newline="") as output, ThreadPoolExecutor(max_workers=4) as pool:
        writer = csv.DictWriter(output, fieldnames=QC_FIELDS)
        writer.writeheader()
        iterator = records[["study_id", "subject_id", "path"]].itertuples(index=False, name=None)
        while batch := list(islice(iterator, 256)):
            for row in pool.map(check, batch):
                writer.writerow(row)
                counts[row["qc_status"]] += 1
    partial.replace(destination)
    print(f"Waveform QC for {len(records):,} recordings: {dict(counts)}", flush=True)
