"""Native MIMIC scoring, durable epoch commits, and frozen input checks."""
import json
import re
from pathlib import Path
import shutil
import tempfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from ..common import PACKAGE_ROOT, atomic_save, sha, write_json


def scores(targets, predictions, observed, labels):
    if not np.isfinite(predictions).all() or not observed.any():
        raise ValueError("Invalid predictions or missing observed targets")
    p = np.clip(predictions.astype(np.float64), 1e-7, 1 - 1e-7)
    bce = -(targets * np.log(p) + (1 - targets) * np.log1p(-p))
    per_label = []
    for column, name in enumerate(labels):
        mask = observed[:, column]
        y, pred = targets[mask, column], predictions[mask, column]
        positives = int(y.sum())
        defined = 0 < positives < len(y)
        per_label.append({
            "label": name, "positives": positives, "negatives": len(y) - positives,
            "masked": int((~mask).sum()), "auroc_defined": defined,
            "auroc": float(roc_auc_score(y, pred)) if defined else 0.5,
            "auprc": float(average_precision_score(y, pred)) if positives else 0.0,
            "bce": float(bce[mask, column].mean()) if mask.any() else None,
            "mean_probability": float(pred.mean()) if mask.any() else None,
        })
    defined = [item["auroc"] for item in per_label if item["auroc_defined"]]
    return {
        "records": len(targets), "labels": len(labels), "masked_entries": int((~observed).sum()),
        "defined_macro_auroc": float(np.mean(defined)) if defined else None,
        "labels_with_defined_auroc": sum(item["auroc_defined"] for item in per_label),
        "macro_auroc": float(np.mean([item["auroc"] for item in per_label])),
        "macro_auprc": float(np.mean([item["auprc"] for item in per_label])),
        "recording_bce": float(bce[observed].mean()), "per_label": per_label,
    }


def log_metrics(writer, split, result, epoch):
    for metric in ("macro_auroc", "defined_macro_auroc", "macro_auprc", "recording_bce"):
        if result[metric] is not None:
            writer.add_scalar(f"{split}/{metric}", result[metric], epoch)
    group = "labels" if split == "validation" else "test labels"
    for label in result["per_label"]:
        name = label["label"].replace("/", "_")
        for metric in ("auroc", "mean_probability"):
            if label[metric] is not None and (metric != "auroc" or label["auroc_defined"]):
                writer.add_scalar(f"{group}/{name}/{metric}", label[metric], epoch)


def commit(path, checkpoint, summary, metrics):
    staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        write_json(staging / "summary.json", summary)
        write_json(staging / "validation_metrics.json", metrics)
        atomic_save(staging / "checkpoint.pt", checkpoint)
        staging.rename(path)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def label_metadata(labels_root):
    preparation = json.loads((labels_root / "preparation.json").read_text())
    classes = json.loads((labels_root / "classes.json").read_text())
    if (preparation["label_version"] not in {"machine_report_findings", "expanded_v2"}
            or len(classes) != 86 or len(classes) != preparation["num_classes"] or len(set(classes)) != len(classes)):
        raise RuntimeError("Machine-report label metadata and vocabulary do not match")
    return preparation, classes


def verify_sha_manifest(manifest, base):
    digests = {}
    for line in manifest.read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise RuntimeError(f"Invalid SHA-256 line in {manifest}")
        relative = Path(match[2])
        if relative.is_absolute() or ".." in relative.parts or relative in digests:
            raise RuntimeError(f"Invalid or duplicate path in {manifest}")
        actual = sha(base / relative)
        if actual != match[1]:
            raise RuntimeError(f"Pinned digest differs for {base / relative}")
        digests[relative] = actual
    if not digests:
        raise RuntimeError(f"Empty SHA-256 manifest: {manifest}")
    return digests


def validate_inputs(root, labels_root, waveforms_root, archive_receipt):
    release = json.loads(archive_receipt.read_text())
    release_digest = json.loads((PACKAGE_ROOT / "data/mimic/release.json").read_text())["archive"]["sha256"]
    if release["state"] != "complete" or release["sha256"] != release_digest:
        raise RuntimeError("Expected a completed verification receipt for the pinned source archive")
    layout = json.loads((waveforms_root / "layout.json").read_text())
    if layout["archive_sha256"] != release["sha256"]:
        raise RuntimeError("Packed waveforms were prepared from a different release archive")
    preparation, _ = label_metadata(labels_root)
    label_manifest = PACKAGE_ROOT.parent / "configs/pretraining/mimic-inputs.sha256"
    checksum_path = labels_root / "SHA256SUMS"
    expected = verify_sha_manifest(label_manifest, labels_root)
    label_hashes = verify_sha_manifest(checksum_path, labels_root)
    if not all(label_hashes.get(path) == digest for path, digest in expected.items()):
        raise RuntimeError("Label bundle does not match the pinned training inputs")
    if (preparation["cohort_sha256"] != layout["records_sha256"]
            or preparation["cohort_sha256"] != label_hashes[Path("records.csv")]
            or preparation["split_sha256"] != label_hashes[Path("splits.npz")]):
        raise RuntimeError("Machine-report labels do not retain the frozen packed cohort and splits")
    input_hashes = {str(labels_root / path): digest for path, digest in label_hashes.items()}
    files = [waveforms_root / "layout.json", archive_receipt, checksum_path, label_manifest,
             labels_root / "preparation.json"]
    packed = {}
    for index in range(layout["shard_count"]):
        shard = waveforms_root / "shards" / f"{index:06d}"
        receipt_path = shard / "manifest.json"
        receipt = json.loads(receipt_path.read_text())
        files.append(receipt_path)
        first = index * layout["shard_size"]
        if (receipt["first_row"], receipt["stop_row"]) != (
                first, min(first + layout["shard_size"], layout["rows"])):
            raise RuntimeError(f"Packed waveform shard has the wrong row range: {shard}")
        for name in ("signals.npy", "calibration.npy"):
            path = shard / name
            info = path.stat()
            expected = receipt["files"][name]
            if (info.st_size, info.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
                raise RuntimeError(f"Packed waveform file changed: {path}")
            packed[str(path.relative_to(waveforms_root))] = [info.st_size, info.st_mtime_ns]
    data_signature = {
        "verified_archive_sha256": release["sha256"],
        "input_and_receipt_hashes": {**input_hashes, **{str(path): sha(path) for path in files}},
        "packed_files": packed,
    }
    manifest_path = root / "reports/data_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != data_signature:
            raise RuntimeError("Prepared full-cohort inputs changed")
    else:
        write_json(manifest_path, data_signature)
