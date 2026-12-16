#!/usr/bin/env python3
"""Reconstruct the native 11-target EchoNext comparator pack from release 1.1.1."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


from ecg_cast.data.echonext import SAMPLES, write_signals
from ecg_cast.paths import ROOT
SPLITS = {'train': 'train', 'validation': 'val', 'test': 'test'}
TARGETS = (
    'lvef_lte_45_flag',
    'lvwt_gte_13_flag',
    'aortic_stenosis_moderate_or_greater_flag',
    'aortic_regurgitation_moderate_or_greater_flag',
    'mitral_regurgitation_moderate_or_greater_flag',
    'tricuspid_regurgitation_moderate_or_greater_flag',
    'pulmonary_regurgitation_moderate_or_greater_flag',
    'rv_systolic_dysfunction_moderate_or_greater_flag',
    'pericardial_effusion_moderate_large_flag',
    'pasp_gte_45_flag',
    'tr_max_gte_32_flag',
)
SIGNAL_SHA256 = '96ce9992c72da385d3765221554bada1c0e1e04fd78ac1aedebfd0ba4295cdb3'


def require_hash(path, expected):
    with path.open('rb') as stream:
        found = hashlib.file_digest(stream, 'sha256').hexdigest()
    if found != expected:
        raise ValueError(f'EchoNext file differs from its expected SHA-256: {path}')


def write_metadata(path, files, counts):
    frame = pd.read_csv(files['metadata'], usecols=['split', 'ecg_key', 'patient_key', *TARGETS])
    frames = {split: frame.loc[frame['split'].eq(release)] for split, release in SPLITS.items()}
    if {split: len(records) for split, records in frames.items()} != counts:
        raise ValueError('Unexpected EchoNext split sizes')
    patients = [set(records['patient_key']) for records in frames.values()]
    rows = pd.concat(frames.values(), ignore_index=True)
    targets = np.asfortranarray(rows[list(TARGETS)].to_numpy(dtype=np.float32))
    if (rows[['ecg_key', 'patient_key']].isna().any().any() or not rows['ecg_key'].is_unique
            or len(set.union(*patients)) != sum(map(len, patients)) or not np.isin(targets, (0, 1)).all()):
        raise ValueError('EchoNext requires unique ECGs, disjoint patient pools, and complete binary targets')
    records = pd.DataFrame({'record_id': rows['ecg_key'], 'patient_id': rows['patient_key'],
                            'split': rows['split'], 'length250': SAMPLES,
                            'offset250': np.arange(len(rows), dtype=np.int64) * SAMPLES})
    records.to_csv(path / 'records.csv', index=False)
    (path / 'classes.json').write_text(json.dumps(TARGETS, indent=2) + '\n')
    np.save(path / 'targets.npy', targets, allow_pickle=False)
    np.savez(path / 'splits.npz', **{split: np.flatnonzero(rows['split'].eq(release).to_numpy())
                                    for split, release in SPLITS.items()})


def prepare(raw, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    release = json.loads((ROOT / 'configs/label_efficiency/echonext.json').read_text())
    fingerprints = json.loads((ROOT / 'configs/benchmarks/comparators/input_fingerprints.json').read_text())['echonext']['metadata']
    files = {item['role']: raw / item['relative_path'] for item in release['raw_inputs']}
    counts = release['source_split_records']
    for item in release['raw_inputs']:
        path = files[item['role']]
        if path.stat().st_size != item['bytes']:
            raise ValueError(f'EchoNext release file differs in size: {path}')
        require_hash(path, item['sha256'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f'.{output.name}-') as temporary:
        candidate = Path(temporary) / 'native'
        candidate.mkdir()
        write_metadata(candidate, files, counts)
        for name, expected in fingerprints.items():
            require_hash(candidate / name, expected)
        signals = candidate / 'signals.npy'
        write_signals(signals, files, counts)
        require_hash(signals, SIGNAL_SHA256)
        candidate.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True, help='Official EchoNext 1.1.1 files')
    parser.add_argument('--output', type=Path, required=True, help='New native comparator pack directory')
    args = parser.parse_args(argv)
    prepare(args.raw_dir.resolve(strict=True), args.output.resolve())
    print(f'Prepared the 11-target EchoNext comparator pack in {args.output}')


if __name__ == '__main__':
    main()
