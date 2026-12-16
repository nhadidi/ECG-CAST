"""Full-cohort MIMIC-IV-ECG data with bounded crop prefetch and evaluation cache."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecg_cast.data.resampling import resample_batch_250


LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SPLITS = ("train", "validation", "test")
EVAL_STARTS = (0, 1250, 2500, 3750)
GIB = 2**30


def _open_shard(root, index, rows, shard_size):
    path = root / "shards" / f"{index:06d}"
    signals = np.load(path / "signals.npy", mmap_mode="r", allow_pickle=False)
    calibration = np.load(path / "calibration.npy", mmap_mode="r", allow_pickle=False)
    count = min(shard_size, rows - index * shard_size)
    if (
        signals.shape != (count, 5000, 12)
        or signals.dtype != np.dtype("<i2")
        or not signals.flags.c_contiguous
        or calibration.shape != (count, 3, 12)
        or calibration.dtype != np.dtype("<f8")
        or not calibration.flags.c_contiguous
    ):
        raise ValueError(f"Packed MIMIC waveform shard has an invalid format: {path}")
    return signals, calibration


class PackedWaveforms:
    """Read canonical native-rate crops from sharded digital ECG waveforms."""

    def __init__(self, root, records_file, rows):
        root = Path(root)
        self.layout = json.loads((root / "layout.json").read_text())
        shard_size = self.layout["shard_size"]
        if (
            self.layout["format"] != "mimic-native-int16-v1"
            or self.layout["state"] != "complete"
            or self.layout["rows"] != rows
            or type(shard_size) is not int
            or shard_size <= 0
            or self.layout["shard_count"] != (rows + shard_size - 1) // shard_size
            or self.layout["samples"] != 5000
            or self.layout["sampling_rate"] != 500
            or tuple(lead.casefold() for lead in self.layout["lead_order"])
            != tuple(lead.casefold() for lead in LEAD_ORDER)
            or self.layout["calibration_fields"] != ["baseline", "gain", "unit_scale"]
        ):
            raise ValueError(f"Packed MIMIC waveform layout is invalid: {root}")
        with records_file.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != self.layout["records_sha256"]:
                raise ValueError("Packed MIMIC waveform rows do not match records.csv")

        # Keep descriptor use bounded on cohorts with hundreds of shards.
        @lru_cache(maxsize=128)
        def open_shard(index):
            return _open_shard(root, index, rows, shard_size)

        self.shard_size = shard_size
        self._shard = open_shard

    def crops(self, rows, starts):
        digital = np.empty((len(rows), 1250, 12), dtype=np.int16)
        coeffs = np.empty((len(rows), 3, 12), dtype=np.float64)
        for position, (row, start) in enumerate(zip(rows, starts)):
            index, offset = divmod(int(row), self.shard_size)
            signals, calibration = self._shard(index)
            digital[position] = signals[offset, start:start + 1250]
            coeffs[position] = calibration[offset]

        if np.any(digital == np.iinfo(np.int16).min):
            raise ValueError("Missing digital samples in packed MIMIC waveform crops")
        if not np.isfinite(coeffs).all() or np.any(coeffs[:, 1, :] <= 0):
            raise ValueError("Invalid calibration in packed MIMIC waveform crops")
        # Match wfdb.rdsamp in float64, convert to millivolts and cast to float32.
        physical = digital.astype(np.float64)
        physical -= coeffs[:, 0, None, :]
        physical /= coeffs[:, 1, None, :]
        physical *= coeffs[:, 2, None, :]
        return resample_batch_250(physical.astype(np.float32))


def _prefetched_crops(waveforms, rows, starts, batch_size, workers):
    """Yield in the original row order, with one batch of lookahead."""
    if not len(rows):
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(first):
            stop = min(first + batch_size, len(rows))
            indices = rows[first:stop]
            offsets = starts[first:stop]
            chunks = min(workers, len(indices))
            return [pool.submit(waveforms.crops, chunk, chunk_starts)
                    for chunk, chunk_starts in zip(np.array_split(indices, chunks),
                                                   np.array_split(offsets, chunks))]

        pending = submit(0)
        for first in range(batch_size, len(rows), batch_size):
            crops = np.concatenate([task.result() for task in pending])
            pending = submit(first)
            yield crops
        yield np.concatenate([task.result() for task in pending])


def _host_memory_available():
    # MemAvailable includes the reclaimable file cache used by the mmap dataset.
    with Path("/proc/meminfo").open() as file:
        for line in file:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


class FullData:
    """Read packed recordings and return crops, targets, and observation masks."""

    def __init__(self, labels_root, waveforms_root, *, workers=8,
                 validation_cache_bytes=6 * GIB):
        if workers < 1 or validation_cache_bytes < 0:
            raise ValueError("Workers must be positive and validation cache size nonnegative")
        self.workers = workers
        self.validation_cache_bytes = validation_cache_bytes
        self.validation_cache = None
        self.warmed = False

        labels_root = Path(labels_root)
        records_file = labels_root / "records.csv"
        self.records = pd.read_csv(records_file, dtype={"subject_id": str, "study_id": str})
        self.classes = json.loads((labels_root / "classes.json").read_text())
        self.targets = np.load(labels_root / "targets.npy", mmap_mode="r", allow_pickle=False)
        self.observed = np.load(labels_root / "observed.npy", mmap_mode="r", allow_pickle=False)
        n = len(self.records)
        if (
            not self.classes
            or len(self.classes) != len(set(self.classes))
            or self.targets.shape != (n, len(self.classes))
            or self.targets.dtype != np.float32
            or self.observed.shape != self.targets.shape
            or self.observed.dtype != np.bool_
            or self.records.study_id.nunique() != n
            or self.records.subject_id.isna().any()
            or set(self.records.split) != set(SPLITS)
            or self.records.groupby("subject_id")["split"].nunique().gt(1).any()
        ):
            raise ValueError("Prepared MIMIC-IV-ECG labels and cohort are inconsistent")
        with np.load(labels_root / "splits.npz", allow_pickle=False) as archive:
            self.splits = {name: archive[name] for name in SPLITS}
        for split, rows in self.splits.items():
            if rows.dtype != np.int64 or not np.array_equal(
                    rows, np.flatnonzero(self.records.split.eq(split))):
                raise ValueError(f"Incorrect split indices for {split}")
        self.waveforms = PackedWaveforms(waveforms_root, records_file, n)

    def _crop_batches(self, rows, starts, batch_size):
        if len(rows) and not self.warmed:
            # Compile the batch kernel once before the worker threads call it.
            self.waveforms.crops(rows[:1], starts[:1])
            self.warmed = True
        return _prefetched_crops(self.waveforms, rows, starts, batch_size, self.workers)

    def _allocate_validation_cache(self, n_windows):
        size = n_windows * 12 * 625 * np.dtype(np.float32).itemsize
        if size > self.validation_cache_bytes:
            return None
        if _host_memory_available() >= size + 4 * GIB:
            return torch.empty((n_windows, 12, 625), dtype=torch.float32)
        return None

    def _eval_batches(self, split, batch_size):
        if split == "validation" and self.validation_cache is not None:
            yield from self.validation_cache.split(batch_size)
            return

        rows = self.splits[split]
        crop_rows = np.repeat(rows, len(EVAL_STARTS))
        starts = np.tile(EVAL_STARTS, len(rows))
        cache = None
        if split == "validation":
            cache = self._allocate_validation_cache(len(crop_rows))
        for index, crops in enumerate(self._crop_batches(crop_rows, starts, batch_size)):
            batch = torch.from_numpy(crops)
            if cache is not None:
                first = index * batch_size
                saved = cache[first:first + len(batch)]
                saved.copy_(batch)
                batch = saved
            yield batch
        if split == "validation":
            self.validation_cache = cache

    def predict(self, model, split, micro_batch_size):
        rows = self.splits[split]
        device = next(model.parameters()).device
        model.eval()
        with torch.inference_mode():
            probabilities = torch.cat([
                model(batch.to(device)).sigmoid()
                for batch in self._eval_batches(split, micro_batch_size)
            ])
            probabilities = probabilities.cpu().numpy().reshape(len(rows), len(EVAL_STARTS), -1).mean(1)
        return self.targets[rows], probabilities, self.observed[rows]
