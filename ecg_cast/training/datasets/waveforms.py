"""CPU recording batches and explicit crop plans for 250 Hz S4."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from itertools import groupby

import numpy as np
import torch

from ecg_cast.data.resampling import resample_batch_250


MODEL_WINDOW = 625
NATIVE_WINDOW = 1250
LEADS = 12


def float32(values):
    result = np.array(values, dtype=np.float32, copy=True, order="C")
    if not np.isfinite(result).all():
        raise ValueError("Waveforms and targets must be finite")
    return result


@dataclass
class Split:
    rows: np.ndarray
    ids: np.ndarray
    patients: np.ndarray
    targets: np.ndarray
    lengths: np.ndarray


def numpy_plan(split, seed, epoch, stream):
    """Retain each native cohort's seeded order and exclusive start bound."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, stream]))
    order = rng.permutation(len(split.rows))
    starts = rng.integers(0, np.maximum(split.lengths[order] - NATIVE_WINDOW, 1),
                         size=len(order), dtype=np.int64)
    return order, starts


def echo_plan(records, seed, epoch, batch_size, micro_batch_size):
    """Generate discrete EchoNext draws on the training device."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    order_rng = torch.Generator(device=device).manual_seed(seed + 200003 + epoch * 100003)
    crop_rng = torch.Generator(device=device).manual_seed(seed + 500009 + epoch * 100003)
    order = torch.randperm(records, generator=order_rng, device=device)
    starts = torch.empty_like(order)
    for first in range(0, records, batch_size):
        for offset in range(first, min(first + batch_size, records), micro_batch_size):
            count = min(micro_batch_size, first + batch_size - offset, records - offset)
            starts[offset:offset + count] = torch.randint(1876, (count,), generator=crop_rng, device=device)
            # Advance the stream for the second crop draw. Both loss passes use the first crop.
            torch.randint(1, 1876, (count,), generator=crop_rng, device=device)
    return order.cpu().numpy(), starts.cpu().numpy()


class Recordings:
    """Read CPU batches through a source's row, waveform, and window accessors."""

    def __init__(self, classes, *, source_hz, has_patients, stream=None, workers=4):
        self.classes = list(classes)
        self.source_hz = source_hz
        self.window = NATIVE_WINDOW if source_hz == 500 else MODEL_WINDOW
        self.patient_identifiers_available = has_patients
        self.stream = stream
        self.workers = workers
        self.sampler_backend = "numpy.SeedSequence" if stream is not None else (
            "torch.cuda" if torch.cuda.is_available() else "torch.cpu")
        self.last_train_plan_sha256 = None
        self.subset_sha256 = None
        self._splits = {}
        self._windows = {}
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("Expected distinct ordered target columns")
        self.split("train")
        self.split("validation")

    def split(self, name):
        name = "validation" if name == "val" else name
        if name not in ("train", "validation", "test"):
            raise ValueError("Expected a train, validation, or test split")
        if name not in self._splits:
            split = self._read_split(name)
            if (not len(split.rows) or np.any(split.lengths < self.window)
                    or len(set(split.ids)) != len(split.rows)
                    or split.targets.shape != (len(split.rows), len(self.classes))
                    or not np.isin(split.targets, (0, 1)).all()):
                raise ValueError(f"Invalid recording membership or labels in {name}")
            if self.patient_identifiers_available:
                if set(split.patients).intersection(
                        patient for existing in self._splits.values() for patient in existing.patients):
                    raise ValueError(f"Patients in {name} also appear in another split")
            self._splits[name] = split
        return self._splits[name]

    @property
    def n_train(self):
        return len(self.split("train").rows)

    @property
    def n_val(self):
        return len(self.split("validation").rows)

    @property
    def n_test(self):
        return len(self.split("test").rows)

    def _train_crops(self, rows, starts):
        native = np.stack([self._read_native("train", row, start, start + self.window)
                           for row, start in zip(rows, starts, strict=True)])
        native = native.astype(np.float32, copy=False)
        if self.source_hz == 500:
            return resample_batch_250(native)
        return float32(native.transpose(0, 2, 1))

    def train_batches(self, seed, epoch, batch_size, micro_batch_size=64):
        """Yield complete, ordered minibatches using the cohort's crop stream."""
        if min(epoch, batch_size, micro_batch_size) < 1:
            raise ValueError("Epoch and batch sizes must be positive")
        split = self.split("train")
        if self.stream is None:
            order, starts = echo_plan(len(split.rows), seed, epoch, batch_size, micro_batch_size)
            hash_rows = order
        else:
            order, starts = numpy_plan(split, seed, epoch, self.stream)
            hash_rows = split.rows[order]
        self.last_train_plan_sha256 = hashlib.sha256(hash_rows.tobytes() + starts.tobytes()).hexdigest()
        rows = split.rows[order]
        n_batches = len(rows) // batch_size
        if n_batches == 0:
            return
        if self.source_hz == 500:
            # Compile the shared resampling kernel before workers first use it.
            self._train_crops(rows[:1], starts[:1])

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            def submit(batch):
                first = batch * batch_size
                stop = first + batch_size
                chunks = min(self.workers, batch_size)
                return [pool.submit(self._train_crops, r, s)
                        for r, s in zip(np.array_split(rows[first:stop], chunks),
                                        np.array_split(starts[first:stop], chunks), strict=True)]

            pending = submit(0)
            for batch in range(n_batches):
                x = torch.from_numpy(np.concatenate([future.result() for future in pending]))
                if batch + 1 < n_batches:
                    pending = submit(batch + 1)
                first = batch * batch_size
                y = torch.from_numpy(split.targets[order[first:first + batch_size]].copy())
                yield list(zip(x.split(micro_batch_size), y.split(micro_batch_size), strict=True))

    def _eval_reader(self, name, split):
        """Read complete model windows in native segment order when no cache exists."""
        def read(first, stop, count):
            rows = split.rows[first:stop]
            signals = np.stack([self._read_native(name, row, 0, count * self.window) for row in rows])
            if self.source_hz == 250:
                return signals.reshape(len(rows), count, MODEL_WINDOW, LEADS).transpose(0, 1, 3, 2)
            windows = signals.reshape(-1, NATIVE_WINDOW, LEADS)
            crops = resample_batch_250(windows)
            return crops.reshape(len(rows), count, LEADS, MODEL_WINDOW)

        return read

    def eval_batches(self, name, batch_size=64):
        """Yield unpadded [ECG, window, lead, sample] batches in saved split order."""
        if batch_size < 1:
            raise ValueError("Evaluation batch size must be positive")
        name = "validation" if name == "val" else name
        split = self.split(name)
        if name not in self._windows:
            self._windows[name] = self._eval_reader(name, split)
        read = self._windows[name]
        first = 0
        for count, group in groupby(split.lengths // self.window):
            end = first + sum(1 for _ in group)
            for start in range(first, end, batch_size):
                stop = min(end, start + batch_size)
                x = float32(read(start, stop, int(count)))
                y = split.targets[start:stop].copy()
                yield torch.from_numpy(x), torch.from_numpy(y)
            first = end
