"""Native ECG records and model-specific crop policies for the benchmark comparators."""
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import resampy
import torch
from torch.utils.data import Dataset, DataLoader

SPLITS = ('train', 'validation', 'test')


class InputData:
    def __init__(self, config, *, backend="foundation"):
        self.root = Path(config['data_root'])
        if not (self.root / 'classes.json').is_file():
            self.root = self.root / 'processed'
        self.source_hz = config['source_hz']
        self.backend = backend
        self.model_hz = config['model_hz']
        self.window_seconds = config['window_seconds']
        self.native_window = int(self.window_seconds * self.source_hz)
        self.model_window = int(self.window_seconds * self.model_hz)
        layout = config.get('waveform_format', 'numpy')
        self.layout = 'numpy' if layout in {'flat_npy', 'fixed_npy', 'fixed_shape_npy', 'packed_npy', 'npy'} else layout
        self.config = config
        self.classes = json.loads((self.root / 'classes.json').read_text())
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError('Expected a nonempty ordered vocabulary of unique classes')
        if config.get('expected_outputs', len(self.classes)) != len(self.classes):
            raise ValueError('Prepared class count differs from the model specification')
        group_path = self.root / 'class_groups.json'
        self.groups = json.loads(group_path.read_text()) if group_path.is_file() else {}
        self.groups['all'] = list(range(len(self.classes)))
        if any(not group or any(not 0 <= idx < len(self.classes) for idx in group)
               for group in self.groups.values()):
            raise ValueError('Invalid target group indices')
        self.targets = np.load(self.root / 'targets.npy', mmap_mode='r', allow_pickle=False)
        if self.targets.ndim != 2 or self.targets.shape[1] != len(self.classes):
            raise ValueError('Class vocabulary does not match targets')
        with np.load(self.root / 'splits.npz', allow_pickle=False) as splits:
            self.rows = {key: np.asarray(splits[key], dtype=np.int64) for key in SPLITS}
        combined = np.concatenate(list(self.rows.values()))
        if (any(rows.ndim != 1 or not len(rows) for rows in self.rows.values())
                or len(np.unique(combined)) != len(combined)
                or combined.min() < 0 or combined.max() >= len(self.targets)):
            raise ValueError('Invalid, empty or overlapping split rows')
        records_path = self.root / 'records.csv'
        self.records = pd.read_csv(records_path, low_memory=False) if records_path.is_file() else None
        if self.records is not None and len(self.records) != len(self.targets):
            raise ValueError('Record and target order/length must agree')
        self.signal_path = self.root / config.get('signal_file', 'signals.npy')
        self.signal_shape = None
        self.offsets = None
        self.paths = None
        if self.layout == 'numpy':
            array = np.load(self.signal_path, mmap_mode='r', allow_pickle=False)
            self.signal_shape = array.shape
            if array.dtype not in (np.float32, np.float64) or array.shape[-1] != 12:
                raise ValueError('Expected channel-last physical float NumPy waveforms')
            if array.ndim == 3 and len(array) == len(self.targets):
                self.lengths = self._lengths(default=array.shape[1])
                if np.any(self.lengths > array.shape[1]):
                    raise ValueError('Recording is longer than its padded waveform row')
            elif array.ndim == 2:
                self.lengths = self._lengths()
                self.offsets = self._record_column(config.get('offset_column', f'offset{self.source_hz}'), np.int64)
                if np.any(self.offsets < 0) or np.any(self.offsets + self.lengths > len(array)):
                    raise ValueError('Native waveform offsets exceed packed signal file')
            else:
                raise ValueError(f'Unsupported native signals shape {array.shape}')
        elif self.layout == 'per_record_npy':
            self.lengths = self._lengths()
            if 'path_column' in config:
                self.paths = self._record_column(config['path_column'], str)
            else:
                record_ids = self._record_column('record_id', str)
                self.paths = [f"{config.get('waveform_subdir', 'native500')}/{record_id}.npy"
                              for record_id in record_ids]
        elif self.layout == 'hdf5_shards_memmap':
            self.lengths = self._lengths()
            self.parts = self._record_column('shard', np.int64)
            self.offsets = self._record_column(config.get('offset_column', f'offset{self.source_hz}'), np.int64)
            index_path = self.root / config.get('signals_index_file', 'signals_index.json')
            self.shard_index = {}
            for item in json.loads(index_path.read_text())['shards']:
                part = int(item['part'])
                path = self.root / item['relative_path']
                shape = tuple(item['shape'])
                byte_offset = int(item['offset_bytes'])
                dtype = np.dtype(item['dtype'])
                if (part in self.shard_index or len(shape) != 2 or shape[1] != 12
                        or dtype != np.dtype('<f4') or byte_offset < 0
                        or byte_offset + int(np.prod(shape)) * dtype.itemsize > path.stat().st_size):
                    raise ValueError(f'Invalid waveform index for shard {part}')
                rows = self.parts == part
                if np.any(self.offsets[rows] + self.lengths[rows] > shape[0]):
                    raise ValueError(f'Waveform offset outside shard {part}')
                self.shard_index[part] = (path, dtype, byte_offset, shape)
            if np.any(self.offsets < 0) or not set(self.parts).issubset(self.shard_index):
                raise ValueError('Invalid offsets or missing waveform shard')
        else:
            raise ValueError(f'Unsupported waveform_format {self.layout}')
        self.cohort = {}
        for split, original in tuple(self.rows.items()):
            eligible = original[self.lengths[original] >= self.native_window]
            if not len(eligible):
                raise ValueError(f'No complete input windows in {split}')
            self.rows[split] = eligible
            self.cohort[split] = {'frozen_records': len(original), 'eligible_records': len(eligible),
                                  'dropped_short': int(len(original) - len(eligible)),
                                  'windows': int((self.lengths[eligible] // self.native_window).sum())}
        expected = config.get('expected_records')
        frozen = {key: value['frozen_records'] for key, value in self.cohort.items()}
        if expected is not None and expected != frozen:
            raise ValueError('Input split counts differ from the prepared cohort')
        if any(item['dropped_short'] for item in self.cohort.values()):
            raise ValueError('Prepared cohort includes recordings shorter than the model window')
        if config.get('require_evaluation_cache'):
            for split in ('validation', 'test'):
                if (path := self.cache_file(split)) is None or not path.is_file():
                    raise ValueError(f'Missing verified evaluation cache for {split}')

    def _record_column(self, column, dtype):
        if self.records is None or column not in self.records:
            raise ValueError(f'records.csv requires {column!r}')
        return self.records[column].to_numpy(dtype=dtype)

    def _lengths(self, default=None):
        column = self.config.get('length_column', f'length{self.source_hz}')
        if self.records is not None and column in self.records:
            return self._record_column(column, np.int64)
        if default is None:
            raise ValueError(f'records.csv requires {column!r}')
        return np.full(len(self.targets), default, dtype=np.int64)

    def cache_file(self, split):
        files = self.config.get('eval_cache_files', {})
        if self.backend == 's4':
            return self.root / files.get(split, f'{split}_crops.npy')
        filename = files.get(split)
        return Path(filename) if filename else None

    def loader(self, split, batch_size=64, workers=4):
        return DataLoader(ECGData(self, split), batch_size=batch_size, num_workers=workers,
                          shuffle=split == 'train', drop_last=split == 'train',
                          persistent_workers=False)


class ECGData(Dataset):
    def __init__(self, data, split):
        self.data = data
        self.rows = data.rows[split]
        self.train = split == 'train'
        self.counts = data.lengths[self.rows] // data.native_window
        self.bounds = np.r_[0, self.counts.cumsum()]
        self.shards = {}
        self.cache = None
        self.signals = None
        cache_path = data.cache_file(split)
        if (not self.train and cache_path is not None
                and (data.backend != 's4' or cache_path.is_file())):
            cache = np.load(cache_path, mmap_mode='r', allow_pickle=False)
            flat_shape = (int(self.bounds[-1]), data.model_window, 12)
            if (cache.ndim == 4 and np.all(self.counts == self.counts[0])
                    and cache.shape == (len(self.rows), int(self.counts[0]), data.model_window, 12)):
                cache = cache.reshape(flat_shape)
            if cache.shape != flat_shape or cache.dtype != np.float32:
                raise ValueError(f'Expected contiguous float32 cache {flat_shape} at {cache_path}')
            self.cache = cache
        elif data.layout == 'numpy':
            self.signals = np.load(data.signal_path, mmap_mode='r', allow_pickle=False)

    def __len__(self):
        return len(self.rows) if self.train else int(self.bounds[-1])

    def _native_crop(self, row, start):
        data = self.data
        stop = start + data.native_window
        if data.layout == 'numpy':
            if data.offsets is None:
                return self.signals[row, start:stop]
            offset = int(data.offsets[row])
            return self.signals[offset + start:offset + stop]
        if data.layout == 'per_record_npy':
            source = np.load(data.root / data.paths[row], mmap_mode='r', allow_pickle=False)
            return source[start:stop]
        part = int(data.parts[row])
        if part not in self.shards:
            path, dtype, byte_offset, shape = data.shard_index[part]
            self.shards[part] = np.memmap(path, dtype=dtype, mode='r', offset=byte_offset, shape=shape)
        offset = int(data.offsets[row])
        return self.shards[part][offset + start:offset + stop]

    def __getitem__(self, index):
        data = self.data
        if self.train:
            row = int(self.rows[index])
            # The released sampler omits the last possible start, except a full window.
            slack = int(data.lengths[row]) - data.native_window
            start = random.randint(0, slack - 1) if slack else 0
        else:
            recording = int(np.searchsorted(self.bounds, index, side='right')) - 1
            row = int(self.rows[recording])
            start = (index - int(self.bounds[recording])) * data.native_window
        if self.cache is None:
            native = np.array(self._native_crop(row, start), dtype=np.float32, copy=True)
            if native.shape != (data.native_window, 12):
                raise ValueError(f'Invalid native crop for record {row} at {start}')
            window = (resampy.resample(native, data.source_hz, data.model_hz, axis=0)
                      if data.source_hz != data.model_hz else native)
        else:
            window = self.cache[index]
        if window.shape != (data.model_window, 12) or window.dtype != np.float32:
            raise ValueError(f'Invalid model input for record {row} at {start}')
        target = np.array(data.targets[row], dtype=np.float32, copy=True)
        return torch.from_numpy(window.T.copy()), torch.from_numpy(target), row, start
