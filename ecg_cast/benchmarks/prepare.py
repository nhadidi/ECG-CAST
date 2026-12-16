#!/usr/bin/env python3
"""Stage verified native inputs and the 100 Hz S4 evaluation caches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .cli import model_config
from .data import ECGData, InputData
from ecg_cast.paths import ROOT as PROJECT_ROOT


ROOT = PROJECT_ROOT / 'configs/benchmarks/comparators'
FINGERPRINTS = json.loads((ROOT / 'input_fingerprints.json').read_text())
EXPERIMENT = json.loads((ROOT / 'experiment.json').read_text())
SPLITS = ('validation', 'test')


def require_hash(path, expected):
    if fingerprint(path) != expected:
        raise ValueError(f'Input fingerprint differs from the paper for {path}')


def fingerprint(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def source_files(directory):
    return directory if (directory / 'classes.json').is_file() else directory / 'processed'


def link(path, target):
    path.resolve(strict=True)
    target.symlink_to(path, target_is_directory=path.is_dir())


def prepare_native(task, source, destination, fingerprints):
    for name, expected in fingerprints['metadata'].items():
        path = source / name
        target = destination / name
        if task == 'zzupecg' and name == 'records.csv':
            records = pd.read_csv(path)
            records['offset500'] = records['start500']
            records.to_csv(target, index=False)
        else:
            link(path, target)
        require_hash(target, expected)

    waves = fingerprints['waveforms']
    if task == 'cpsc':
        path = source / 'native500'
        names = pd.read_csv(destination / 'records.csv', usecols=['record_id'], dtype=str)
        files = [path / f'{record_id}.npy' for record_id in names['record_id']]
        inventory = sorted((file.name, file.stat().st_size, fingerprint(file)) for file in files)
        identity = sha256(json.dumps(inventory, separators=(',', ':')).encode()).hexdigest()
        if len(inventory) != waves['count'] or identity != waves['inventory_sha256']:
            raise ValueError('CPSC-Extra native waveform inventory differs from the paper')
        link(path, destination / 'native500')
    else:
        path = source / 'signals.npy'
        if path.stat().st_size != waves['bytes']:
            raise ValueError(f'Native waveform byte count differs for {path}')
        if 'sha256' in waves:
            require_hash(path, waves['sha256'])
        link(path, destination / 'signals.npy')

    if 'groups' in fingerprints:
        (destination / 'class_groups.json').write_text(json.dumps(fingerprints['groups'], indent=2) + '\n')


def cache_evaluation(data, split, path, workers):
    dataset = ECGData(data, split)
    output = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                        shape=(len(dataset), 250, 12))

    def window(index):
        signal, _, _, _ = dataset[index]
        return signal.numpy().T

    # Compile the resampling kernel before starting concurrent work.
    output[0] = window(0)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(1, len(dataset), 512):
            indices = range(start, min(start + 512, len(dataset)))
            for index, waveform in zip(indices, executor.map(window, indices)):
                output[index] = waveform
    output.flush()


def stage(task, source, output, ptbxl_100hz, workers):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    source = source_files(source)
    config = model_config(EXPERIMENT, task, 's4', EXPERIMENT['training']['seed'])
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f'.{output.name}-') as temporary:
        destination = Path(temporary) / 'input'
        destination.mkdir()
        if task == 'ptbxl_all':
            for name, expected in EXPERIMENT['ptbxl_native_pack_sha256'].items():
                link(source / name, destination / name)
                require_hash(destination / name, expected)
        else:
            fingerprints = FINGERPRINTS[task]
            prepare_native(task, source, destination, fingerprints)
            data = InputData({**config, 'data_root': str(destination)}, backend='s4')
            for split in SPLITS:
                name = f'{split}_crops.npy'
                path = destination / name
                if task in ('ptbxl_sub', 'ptbxl_super'):
                    if ptbxl_100hz is None:
                        raise ValueError('Supply the prepared all-label PTB-XL directory with --ptbxl-100hz')
                    link(source_files(ptbxl_100hz) / name, path)
                else:
                    cache_evaluation(data, split, path, workers)
                require_hash(path, fingerprints['evaluation_caches'][name])
        receipt = {'state': 'verified', 'task': task, 'data_root': str(output),
                   'source_hz': config['source_hz'], 'split_counts': config['expected_records'],
                   'fingerprints': 'input_fingerprints.json' if task != 'ptbxl_all' else 'experiment.json'}
        (destination / 'data_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        destination.rename(output)
    print(f'Prepared {task} in {output}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=sorted(EXPERIMENT['tasks']))
    parser.add_argument('--source', type=Path, required=True, help='prepared native dataset directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ptbxl-100hz', type=Path, help='prepared all-label PTB-XL comparator input')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    stage(args.task, args.source.resolve(), args.output.resolve(), args.ptbxl_100hz,
          args.workers)


if __name__ == '__main__':
    main()
