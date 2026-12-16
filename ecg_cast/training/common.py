"""Shared run bookkeeping and recording-level metrics."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(value, temporary)
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    paths = sorted(path for directory in ("training", "models")
                   for path in (PACKAGE_ROOT / directory).rglob("*")
                   if path.is_file() and path.suffix in {".py", ".json"})
    paths.extend(PACKAGE_ROOT / name for name in (
        "data/benchmark_inputs.py", "data/resampling.py", "data/verification.py",
        "data/mimic/release.json",
    ))
    return {str(path.relative_to(PACKAGE_ROOT)): sha(path) for path in paths}


def freeze_sources():
    """Record a fingerprint of the visible implementation."""
    return source_hashes()


def verify_sources(expected):
    if source_hashes() != expected:
        raise RuntimeError("Experiment source changed since the run began")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def model_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def recording_metrics(targets, probabilities, classes, *,
                      undefined_policy="0.5, preserving the frozen benchmark convention"):
    y = np.asarray(targets)
    p = np.asarray(probabilities)
    if y.shape != p.shape or y.shape[1] != len(classes):
        raise ValueError("Prediction/target shape mismatch")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid predicted probabilities")
    per_label = []
    for column, name in enumerate(classes):
        positives = int(y[:, column].sum())
        valid = 0 < positives < len(y)
        per_label.append({"label": name, "positives": positives, "negatives": len(y) - positives,
                          "auroc": float(roc_auc_score(y[:, column], p[:, column])) if valid else 0.5,
                          "auprc": float(average_precision_score(y[:, column], p[:, column])) if positives else 0.,
                          "auroc_defined": valid,
                          "mean_probability": float(p[:, column].mean()),
                          "fraction_above_half": float((p[:, column] > .5).mean())})
    clipped = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return {"macro_auroc": float(np.mean([item["auroc"] for item in per_label])),
            "macro_auprc": float(np.mean([item["auprc"] for item in per_label])),
            "recording_bce": float(-(y * np.log(clipped) + (1-y) * np.log1p(-clipped)).mean()),
            "records": len(y), "labels_scored": len(classes), "labels_total": len(classes),
            "labels_with_defined_auroc": sum(item["auroc_defined"] for item in per_label),
            "undefined_auroc_policy": undefined_policy,
            "per_label": per_label}


@torch.inference_mode()
def predict(model, data, split, batch_size=64):
    model.eval()
    predictions, targets = [], []
    for x, y in data.eval_batches(split, batch_size):
        batch, crops, channels, length = x.shape
        flat = x.reshape(batch * crops, channels, length)
        # Keep the original model microbatch of 64 even when assembling four crops.
        scores = [model(part.cuda(non_blocking=True)).sigmoid().cpu()
                  for part in flat.split(batch_size)]
        probabilities = torch.cat(scores).reshape(batch, crops, -1).mean(1)
        predictions.append(probabilities.numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(predictions)
