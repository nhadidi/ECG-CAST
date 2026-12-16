"""Access the native-rate benchmark packs through their stored layouts."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecg_cast.paths import CONFIGS

from .waveforms import LEADS, MODEL_WINDOW, NATIVE_WINDOW, Recordings, Split, float32


COHORTS = json.loads((CONFIGS / "benchmarks/data/cohorts.json").read_text())["datasets"]


@dataclass(frozen=True)
class Layout:
    signal: str = "packed"
    evaluation: str = "flat"
    minimum_samples: int = 5000
    fixed_samples: int | None = None
    offset_column: str = "offset500"
    record_column: str = "record_id"
    patients: bool = False
    uses_fold_rows: bool = True
    stream: int = 20261121
    workers: int = 4


PTB_XL = Layout(signal="records", evaluation="records", fixed_samples=5000,
                record_column="ecg_id", patients=True, uses_fold_rows=False,
                stream=20261118, workers=8)
LAYOUTS = {
    "chapman": Layout(fixed_samples=5000),
    "cpsc": Layout(signal="individual", evaluation="indexed"),
    "cpsc2018": Layout(),
    "georgia": Layout(),
    "ningbo": Layout(minimum_samples=1250),
    "ptbxl": PTB_XL,
    "ptbxl_sub": PTB_XL,
    "ptbxl_super": PTB_XL,
    "sph": Layout(patients=True),
    "zzupecg": Layout(evaluation="native", offset_column="start500", patients=True, workers=8),
}


class NativeRecordings(Recordings):
    def __init__(self, task, data_root, *, workers=None):
        spec, layout = COHORTS[task], LAYOUTS[task]
        self.layout, self.task = layout, task
        self.directory = Path(data_root) / "processed"
        if not self.directory.is_dir() and (Path(data_root) / "classes.json").is_file():
            self.directory = Path(data_root)
        classes = json.loads((self.directory / "classes.json").read_text())
        ordered_classes = CONFIGS / "benchmarks/data" / spec["ordered_classes"]
        if classes != json.loads(ordered_classes.read_text()) or len(classes) != spec["targets"]:
            raise ValueError(f"{task} class order differs from the benchmark specification")

        self.records = pd.read_csv(self.directory / "records.csv",
                                   dtype={layout.record_column: str, "patient_id": str})
        n = len(self.records)
        if n != sum(spec["split_sizes"].values()) or self.records[layout.record_column].nunique() != n:
            raise ValueError(f"{task} recording IDs do not match the published cohort dimensions")
        if layout.patients and self.records.patient_id.isna().any():
            raise ValueError(f"{task} has missing patient IDs")
        with np.load(self.directory / "splits.npz", allow_pickle=False) as splits:
            self.rows_by_split = {key: splits[key].copy() for key in ("train", "validation", "test")}
        if {key: len(value) for key, value in self.rows_by_split.items()} != spec["split_sizes"]:
            raise ValueError(f"{task} split sizes do not match the benchmark specification")
        membership = np.sort(np.concatenate(list(self.rows_by_split.values())))
        if not np.array_equal(membership, np.arange(n)):
            raise ValueError(f"{task} splits must partition the full cohort")
        if layout.uses_fold_rows:
            folds = self.records.strat_fold
            expected = {"train": folds.between(0, 7), "validation": folds.eq(8), "test": folds.eq(9)}
            if any(not np.array_equal(self.rows_by_split[key], np.flatnonzero(mask))
                   for key, mask in expected.items()):
                raise ValueError(f"{task} inputs do not match the specified folds")

        self.lengths = (np.full(n, layout.fixed_samples, dtype=np.int64) if layout.fixed_samples
                        else self.records.length500.to_numpy(dtype=np.int64))
        if (np.any(self.lengths < layout.minimum_samples)
                or (layout.fixed_samples and "length500" in self.records
                    and not self.records.length500.eq(layout.fixed_samples).all())):
            raise ValueError(f"{task} includes recordings outside the specified length limits")
        self.targets = np.load(self.directory / "targets.npy", mmap_mode="r", allow_pickle=False)
        if self.targets.shape != (n, len(classes)):
            raise ValueError(f"{task} labels and records differ")

        if layout.signal != "individual":
            self.signals = np.load(self.directory / "signals.npy", mmap_mode="r", allow_pickle=False)
            if layout.signal == "packed":
                self.offsets = self.records[layout.offset_column].to_numpy(dtype=np.int64)
                if not np.array_equal(self.offsets, np.r_[0, np.cumsum(self.lengths[:-1])]):
                    raise ValueError(f"Invalid packed waveform offsets for {task}")
                shape = (int(self.lengths.sum()), LEADS)
            else:
                shape = (n, layout.fixed_samples, LEADS)
            if self.signals.shape != shape or self.signals.dtype != np.float32:
                raise ValueError(f"Unexpected native waveform shape or dtype for {task}")
        else:
            self.individual_signals = {}
            for row in self.rows_by_split["train"]:
                file = self.directory / "native500" / f"{self.records.iloc[row].record_id}.npy"
                value = np.load(file, allow_pickle=False)
                if value.shape != (self.lengths[row], LEADS) or value.dtype != np.float32:
                    raise ValueError(f"Unexpected native waveform shape or dtype in {file}")
                self.individual_signals[row] = value

        rhythm = self.directory / "rhythm_classes.json"
        if rhythm.is_file():
            self.rhythm_classes = json.loads(rhythm.read_text())
            self.rhythm_indices = [classes.index(label) for label in self.rhythm_classes]
        super().__init__(classes, source_hz=spec["source_hz"], has_patients=layout.patients,
                         stream=layout.stream, workers=workers or layout.workers)

    def _read_split(self, name):
        rows = self.rows_by_split[name]
        records = self.records.iloc[rows]
        ids = records[self.layout.record_column].to_numpy(dtype=str, copy=True)
        patients = (records.patient_id.to_numpy(dtype=str, copy=True) if self.layout.patients
                    else np.full(len(rows), "", dtype="U1"))
        return Split(rows, ids, patients, float32(self.targets[rows]), self.lengths[rows])

    def _read_native(self, split, row, start, stop):
        if self.layout.signal == "packed":
            offset = self.offsets[row]
            return self.signals[offset + start:offset + stop]
        if self.layout.signal == "individual":
            return self.individual_signals[row][start:stop]
        return self.signals[row, start:stop]

    def _eval_reader(self, name, split):
        kind = self.layout.evaluation
        if kind == "native":
            return super()._eval_reader(name, split)
        counts = split.lengths // NATIVE_WINDOW
        bounds = np.r_[0, np.cumsum(counts)]
        if kind == "indexed":
            windows = np.load(self.directory / f"{name}_250_windows.npy", mmap_mode="r", allow_pickle=False)
            with np.load(self.directory / f"{name}_250_map.npz", allow_pickle=False) as mapping:
                row, start = mapping["record_index"], mapping["starts500"]
            if windows.shape != (bounds[-1], LEADS, MODEL_WINDOW) or windows.dtype != np.float32:
                raise ValueError(f"Invalid evaluation windows for {self.task} {name}")
            indices = [np.flatnonzero(row == index) for index in range(len(counts))]
            if (len(row) != len(windows) or len(start) != len(windows)
                    or any(len(index) != count or not np.array_equal(
                        start[index], np.arange(count) * NATIVE_WINDOW)
                           for index, count in zip(indices, counts, strict=True))):
                raise ValueError(f"Incomplete evaluation windows for {self.task} {name}")
            return lambda first, stop, count: np.stack(
                [windows[index] for index in indices[first:stop]])

        windows = np.load(self.directory / f"{name}_crops.npy", mmap_mode="r", allow_pickle=False)
        expected = (bounds[-1], MODEL_WINDOW, LEADS) if kind == "flat" else (
            len(counts), int(counts[0]), MODEL_WINDOW, LEADS)
        if windows.shape != expected or windows.dtype != np.float32:
            raise ValueError(f"Invalid evaluation windows for {self.task} {name}")
        if kind == "records":
            return lambda first, stop, count: windows[first:stop].transpose(0, 1, 3, 2)
        return lambda first, stop, count: windows[bounds[first]:bounds[stop]].reshape(
            stop - first, count, MODEL_WINDOW, LEADS).transpose(0, 1, 3, 2)
