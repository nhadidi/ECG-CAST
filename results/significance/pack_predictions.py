#!/usr/bin/env python3
"""Align Table II predictions to the frozen test cohorts.

Run as pack_predictions.py MANIFEST.json OUTPUT_DIR. Each task has a
prepared_dir or canonical_npz. The latter supplies record_ids, labels, and
targets, and may supply row_indices. Predictions and optional binding paths
are relative to the manifest. The output contains anonymous row positions
and record-level scores that belong in a private workspace.
"""
import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np


TASKS = {
    "ningbo": "Ningbo",
    "cpsc2018": "CPSC 2018",
    "cpsc": "CPSC-Extra",
    "georgia": "Georgia",
    "chapman": "Chapman",
    "sph": "SPH",
    "ptbxl_all": "PTB-XL (all)",
    "zzupecg": "ZZU pECG",
    "echonext": "EchoNext",
    "ptbxl_sub": "PTB-XL (subclasses)",
    "ptbxl_super": "PTB-XL (superclasses)",
}
MODELS = ("net1d", "s4_100", "s4_250", "s4_250_rdrop", "ecg_cpc", "ecg_jepa", "ecg_founder", "ecg_cast")
SEEDS = (42, 43, 44)
LABEL_FIELDS = ("labels", "classes")
ID_FIELDS = ("record_ids", "record_id", "ecg_ids", "ecg_id", "record_keys", "ecg_key")


@dataclass
class Cohort:
    ids: list
    labels: list
    targets: np.ndarray
    indices: np.ndarray | None = None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_vector(path):
    if path.suffix.lower() == ".json":
        return np.asarray(read_json(path))
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    raise ValueError(f"Expected a JSON or NPY vector at {path}")


def text_vector(values, name, *, integers=False):
    values = np.asarray(values)
    kinds = "USiu" if integers else "US"
    if values.ndim != 1 or not len(values) or values.dtype.kind not in kinds:
        raise ValueError(f"{name} must be a nonempty vector of text or permitted numeric IDs")
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def record_key(value):
    value = value.strip()
    if re.fullmatch(r"[0-9]+(?:\.0+)?", value):
        return str(int(value.split(".")[0]))
    return value


def label_key(value):
    return value.strip().casefold()


def unique(values, name):
    if len(set(values)) != len(values) or not all(values):
        raise ValueError(f"{name} contain duplicates or empty values")
    return values


def keys(values, normalize, name, *, integers=False):
    return unique([normalize(value) for value in text_vector(values, name, integers=integers)], name)


def index_vector(values, name):
    if values.ndim != 1 or values.dtype.kind not in "iu" or not len(values):
        raise ValueError(f"{name} must be a nonempty integer vector")
    if (values < 0).any() or len(np.unique(values)) != len(values):
        raise ValueError(f"{name} must contain distinct nonnegative positions")
    return values


def targets_matrix(values, shape):
    if values.shape != shape or values.dtype.kind not in "fiub":
        raise ValueError(f"Expected a numeric target matrix of shape {shape}")
    if not np.all((values == 0) | (values == 1) | np.isnan(values)):
        raise ValueError("Targets must be binary or NaN")
    return values.astype(np.float32, copy=False)


def make_cohort(ids, labels, targets, indices=None):
    ids = keys(ids, record_key, "Canonical record IDs", integers=True)
    labels = text_vector(labels, "Canonical labels")
    keys(labels, label_key, "Canonical labels")
    targets = targets_matrix(targets, (len(ids), len(labels)))
    if indices is not None and len(index_vector(indices, "Canonical row_indices")) != len(ids):
        raise ValueError("Canonical row_indices length differs from the test cohort")
    return Cohort(ids, labels, targets, indices)


def prepared_cohort(directory):
    if not (directory / "classes.json").is_file():
        directory /= "processed"
    with np.load(directory / "splits.npz", allow_pickle=False) as splits:
        test = index_vector(splits["test"], "Prepared test split")
    with (directory / "records.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        column = next((name for name in ("record_id", "ecg_id", "ecg_key")
                       if name in (reader.fieldnames or [])), None)
        if column is None:
            raise ValueError("Prepared records.csv needs record_id, ecg_id, or ecg_key")
        all_ids = [row[column] for row in reader]
    all_targets = np.load(directory / "targets.npy", mmap_mode="r", allow_pickle=False)
    if len(all_ids) != len(all_targets) or test.max() >= len(all_ids):
        raise ValueError("Prepared records, splits, and targets disagree")
    return make_cohort([all_ids[index] for index in test], read_json(directory / "classes.json"),
                       all_targets[test], test)


def canonical_cohort(spec, base):
    if "prepared_dir" in spec and "canonical_npz" not in spec:
        return prepared_cohort(base / spec["prepared_dir"])
    if "canonical_npz" not in spec or "prepared_dir" in spec:
        raise ValueError("Supply exactly one of prepared_dir or canonical_npz for each task")
    with np.load(base / spec["canonical_npz"], allow_pickle=False) as archive:
        return make_cohort(archive["record_ids"], archive["labels"], archive["targets"],
                           archive.get("row_indices"))


def embedded(archive, fields):
    for name in fields:
        if name in archive.files:
            return archive[name]
    return None


def permutation(found, expected, name):
    location = {key: index for index, key in enumerate(found)}
    if len(location) != len(found) or set(location) != set(expected):
        raise ValueError(f"Prediction {name} differ from the canonical cohort")
    return np.asarray([location[key] for key in expected])


def record_order(archive, job, base, canonical, source):
    # The explicit row_indices mode supports old supervised loaders whose
    # embedded IDs come from a different identifier namespace.
    mode = job.get("row_alignment", "auto")
    if mode not in ("auto", "row_indices"):
        raise ValueError("row_alignment must be auto or row_indices")
    if mode == "row_indices" and job.get("record_ids"):
        raise ValueError("Choose record_ids or row_indices alignment")
    ids = None
    if mode == "auto":
        ids = (load_vector(base / job["record_ids"]) if job.get("record_ids")
               else embedded(archive, ID_FIELDS))
    if ids is not None:
        observed = keys(ids, record_key, "Prediction record IDs", integers=True)
    elif "row_indices" in archive.files:
        reference = source or canonical
        if reference.indices is None:
            raise ValueError("Need frozen row_indices or a source_prepared_dir to bind prediction positions")
        indices = index_vector(archive["row_indices"], "Prediction row_indices")
        by_position = dict(zip(reference.indices, reference.ids, strict=True))
        if set(indices) != set(by_position):
            raise ValueError("Prediction row_indices differ from the frozen test split")
        observed = [by_position[index] for index in indices]
    elif source is not None and mode == "auto":
        observed = source.ids
    else:
        raise ValueError("Need prediction record IDs, frozen row_indices, or an explicit source_prepared_dir")
    return permutation(observed, canonical.ids, "record IDs")


def label_order(archive, job, base, canonical, source):
    receipt_labels = None
    if job.get("test_metrics"):
        receipt = read_json(base / job["test_metrics"])
        metrics = receipt.get("test", receipt)
        if receipt.get("selection_uses_test") or metrics.get("selection_uses_test"):
            raise ValueError("Expected a validation-selected test receipt")
        epoch = receipt.get("selected_epoch", receipt.get("epoch"))
        if epoch is not None and "selected_epoch" in archive.files and archive["selected_epoch"].item() != epoch:
            raise ValueError("Prediction and test receipt identify different epochs")
        per_label = metrics.get("per_label") or metrics.get("per_class")
        if per_label:
            receipt_labels = [item["label"] for item in per_label]

    observed = load_vector(base / job["labels"]) if job.get("labels") else embedded(archive, LABEL_FIELDS)
    if observed is None:
        observed = receipt_labels if receipt_labels is not None else source.labels if source is not None else None
    if observed is None:
        raise ValueError("Need the archived prediction label order or a labels sidecar")
    observed = keys(observed, label_key, "Prediction labels")
    if receipt_labels is not None and observed != keys(receipt_labels, label_key, "Test receipt labels"):
        raise ValueError("Prediction and test receipt label orders differ")
    expected = keys(canonical.labels, label_key, "Canonical labels")
    return permutation(observed, expected, "labels")


def pack_job(job, base, canonical, source_cache):
    if job.get("source_prepared_dir"):
        directory = (base / job["source_prepared_dir"]).resolve()
        if directory not in source_cache:
            source_cache[directory] = prepared_cohort(directory)
        source = source_cache[directory]
    else:
        source = None
    path = base / job["predictions"]
    with np.load(path, allow_pickle=False) as archive:
        order = record_order(archive, job, base, canonical, source)
        columns = label_order(archive, job, base, canonical, source)
        targets = targets_matrix(archive["targets"], canonical.targets.shape)
        if not np.array_equal(targets[np.ix_(order, columns)], canonical.targets, equal_nan=True):
            raise ValueError("Aligned targets disagree with the frozen test cohort")
        probabilities = archive["probabilities"]
        if probabilities.shape != canonical.targets.shape or probabilities.dtype.kind not in "fiub":
            raise ValueError("Prediction probabilities have the wrong shape or dtype")
        if not np.all(np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)):
            raise ValueError("Prediction probabilities must be finite and between zero and one")
        return probabilities[np.ix_(order, columns)].astype(np.float32, copy=False)


def write_archive(path, task, cohort, probabilities):
    # Write a private archive atomically. Do not replace an existing result.
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, task=np.asarray(TASKS[task]), models=np.asarray(MODELS),
                     seeds=np.asarray(SEEDS), labels=np.asarray(cohort.labels),
                     rows=np.arange(len(cohort.ids), dtype=np.int64),
                     targets=cohort.targets, probabilities=probabilities)
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def pack(manifest, output):
    spec = read_json(manifest)
    tasks = spec["tasks"]
    if not tasks or set(tasks) - set(TASKS):
        raise ValueError("Supply at least one task using the Table II task slugs")
    jobs = {}
    for job in spec["jobs"]:
        key = (job["task"], job["model"], job["seed"])
        if type(job["seed"]) is not int or key in jobs:
            raise ValueError(f"Invalid seed or duplicate job {key}")
        jobs[key] = job
    expected = {(task, model, seed) for task in tasks for model in MODELS for seed in SEEDS}
    if set(jobs) != expected:
        absent = sorted(expected - set(jobs))
        extra = list(set(jobs) - expected)
        raise ValueError(f"Expected all eight models and three seeds. Missing jobs {absent}. Extra jobs {extra}.")

    base = manifest.parent
    output.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        if task not in tasks:
            continue
        destination = output / f"{task}.npz"
        if destination.exists():
            raise FileExistsError(destination)
        canonical = canonical_cohort(tasks[task], base)
        source_cache = {}
        probabilities = np.empty((len(MODELS), len(SEEDS), *canonical.targets.shape), dtype=np.float32)
        for model_index, model in enumerate(MODELS):
            for seed_index, seed in enumerate(SEEDS):
                try:
                    probabilities[model_index, seed_index] = pack_job(
                        jobs[task, model, seed], base, canonical, source_cache
                    )
                except (KeyError, OSError, ValueError) as error:
                    raise ValueError(f"{task}/{model}/seed {seed}: {error}") from error
        write_archive(destination, task, canonical, probabilities)
        print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.manifest.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
