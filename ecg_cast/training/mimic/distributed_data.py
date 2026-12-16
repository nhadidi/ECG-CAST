"""Shard the frozen MIMIC ECG plan across ranks without changing global batches."""

import hashlib

import numpy as np
import torch
import torch.distributed as dist

from .data import FullData


def global_crop_plan(train_rows, seed, epoch, global_batch_size):
    """Reproduce the original single-device ordering and native crop starts."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 20261202]))
    rows = rng.permutation(train_rows)
    rows = rows[:len(rows) // global_batch_size * global_batch_size]
    starts = rng.integers(0, 3750, size=len(rows))
    return rows, starts


class DistributedData(FullData):
    def __init__(self, labels_root, waveforms_root, *, rank, world, **kwargs):
        if world < 1 or not 0 <= rank < world:
            raise ValueError("Distributed rank must be within the process world")
        super().__init__(labels_root, waveforms_root, **kwargs)
        self.rank = rank
        self.world = world
        self.crop_plan_sha256 = None
        self.global_observed_counts = None
        self._observed_per_row = self.observed.sum(axis=1, dtype=np.int64)

    def training_batches(self, seed, epoch, global_batch_size):
        if global_batch_size < self.world or global_batch_size % self.world:
            raise ValueError("Global batch size must divide evenly across ranks")
        local_batch_size = global_batch_size // self.world
        rows, starts = global_crop_plan(self.splits["train"], seed, epoch, global_batch_size)
        digest = hashlib.sha256()
        digest.update(rows.tobytes())
        digest.update(starts.tobytes())
        self.crop_plan_sha256 = digest.hexdigest()
        self.global_observed_counts = self._observed_per_row[rows].reshape(-1, global_batch_size).sum(axis=1)

        first = self.rank * local_batch_size
        columns = slice(first, first + local_batch_size)
        local_rows = rows.reshape(-1, global_batch_size)[:, columns].ravel()
        local_starts = starts.reshape(-1, global_batch_size)[:, columns].ravel()
        for offset, crops in enumerate(self._crop_batches(local_rows, local_starts, local_batch_size)):
            index = offset * local_batch_size
            local_batch = local_rows[index:index + local_batch_size]
            yield (torch.from_numpy(crops), torch.from_numpy(self.targets[local_batch]),
                   torch.from_numpy(self.observed[local_batch]))

    def predict_all(self, model, split, eval_batch_size):
        """Predict contiguous groups of recordings and return the full split on rank zero."""
        if split not in ("validation", "test"):
            raise ValueError("Distributed prediction expects the validation or test split")
        if self.world == 1:
            return self.predict(model, split, eval_batch_size)
        if not dist.is_initialized() or (self.rank, self.world) != (dist.get_rank(), dist.get_world_size()):
            raise RuntimeError("Evaluation ranks do not match the process group")

        rows = self.splits[split]
        n_records = len(rows)
        if not n_records:
            raise ValueError(f"Empty evaluation split: {split}")
        start = n_records * self.rank // self.world
        end = n_records * (self.rank + 1) // self.world
        device = next(model.parameters()).device
        padded_rows = (n_records + self.world - 1) // self.world
        padded = torch.zeros((padded_rows, len(self.classes)), dtype=torch.float32, device=device)
        if end > start:
            self.splits[split] = rows[start:end]
            try:
                _, local_probabilities, _ = self.predict(model, split, eval_batch_size)
            finally:
                self.splits[split] = rows
            padded[:end - start].copy_(torch.from_numpy(local_probabilities))
        gathered = [torch.empty_like(padded) for _ in range(self.world)]
        dist.all_gather(gathered, padded)
        if self.rank != 0:
            return None

        lengths = [n_records * (rank + 1) // self.world - n_records * rank // self.world
                   for rank in range(self.world)]
        probabilities = torch.cat([part[:count] for part, count in zip(gathered, lengths, strict=True)])
        return self.targets[rows], probabilities.cpu().numpy(), self.observed[rows]
