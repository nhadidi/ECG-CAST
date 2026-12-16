"""EchoNext data and label-efficiency row and target views."""
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_cast.paths import CONFIGS

from .native import COHORTS
from .waveforms import LEADS, Recordings, Split, float32


RELEASE_SPLITS = {"train": "train", "validation": "val", "test": "test"}


def read_subset(workspace, relative, expected):
    path = Path(relative)
    resolved = (workspace / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(workspace.resolve()):
        raise ValueError("EchoNext subset path must be relative to its workspace")
    payload = resolved.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError("EchoNext subset does not match the expected fingerprint")
    with np.load(BytesIO(payload), allow_pickle=False) as subset:
        selections = {name: subset[name].copy() for name in ("train", "validation")}
    return selections, digest


class EchoNextRecordings(Recordings):
    def __init__(self, data_root, *, classes=None, selections=None, subset_sha256=None):
        self.directory = Path(data_root)
        self.raw = self.directory / "raw"
        self.selections = selections or {}
        self.waves = {}
        spec = COHORTS["echonext"]
        self.split_sizes = spec["split_sizes"]
        ordered = CONFIGS / "benchmarks/data" / spec["ordered_classes"]
        available = json.loads(ordered.read_text())
        classes = available if classes is None else list(classes)
        if not set(classes).issubset(available):
            raise ValueError("EchoNext view contains unknown targets")
        self.columns = ["split", "patient_key", "ecg_key", *classes]
        super().__init__(classes, source_hz=spec["source_hz"], has_patients=True, workers=1)
        self.subset_sha256 = subset_sha256

    def _read_split(self, name):
        release_split = RELEASE_SPLITS[name]
        parts = []
        for chunk in pd.read_csv(self.raw / "echonext_metadata_100k.csv",
                                 usecols=self.columns, chunksize=10000):
            selected = chunk.loc[chunk.split.eq(release_split)]
            if len(selected):
                parts.append(selected)
        if not parts:
            raise ValueError(f"No EchoNext metadata for {name}")
        frame = pd.concat(parts, ignore_index=True)
        source = np.load(self.raw / f"EchoNext_{release_split}_waveforms.npy",
                         mmap_mode="r", allow_pickle=False)
        if source.ndim == 4 and source.shape[1] == 1:
            source = source[:, 0]
        if source.shape != (len(frame), 2500, LEADS) or len(frame) != self.split_sizes[name]:
            raise ValueError(f"EchoNext waveform and metadata dimensions differ for {name}")
        self.waves[name] = source
        mask = self.directory / "processed" / f"{release_split}_finite_input_mask.npy"
        if mask.is_file():
            flags = np.load(mask, allow_pickle=False)
            if flags.shape != (len(source),) or not flags.all():
                raise ValueError(f"EchoNext finite-input mask failed for {name}")

        rows = self.selections.get(name)
        if rows is None:
            rows = np.arange(len(frame), dtype=np.int64)
        elif (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu"
              or np.any(rows < 0) or np.any(rows >= len(frame)) or len(np.unique(rows)) != len(rows)):
            raise ValueError(f"Invalid or repeated EchoNext row offsets for {name}")
        frame = frame.iloc[rows]
        ids = frame.ecg_key.to_numpy(dtype=str, copy=True)
        patients = frame.patient_key.to_numpy(dtype=str, copy=True)
        return Split(rows, ids, patients, float32(frame[self.classes].to_numpy()),
                     np.full(len(rows), 2500, dtype=np.int64))

    def _read_native(self, split, row, start, stop):
        return self.waves[split][row, start:stop]
