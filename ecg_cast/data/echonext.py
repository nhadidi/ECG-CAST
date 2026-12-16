"""Pack native EchoNext split arrays without changing lead order or sample rate."""

import numpy as np


SAMPLES = 2500
LEADS = 12


def write_signals(path, files, counts):
    destination = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                             shape=(sum(counts.values()), SAMPLES, LEADS))
    offset = 0
    for split in counts:
        source = np.load(files[split], mmap_mode='r', allow_pickle=False)
        if source.shape != (counts[split], 1, SAMPLES, LEADS) or source.dtype != np.float64:
            raise ValueError(f'Unexpected waveform shape or dtype for the EchoNext {split} split')
        for start in range(0, len(source), 512):
            values = source[start:start + 512, 0].astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite EchoNext waveform in the {split} split')
            destination[offset + start:offset + start + len(values)] = values
        offset += len(source)
    destination.flush()
