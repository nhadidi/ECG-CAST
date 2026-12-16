#!/usr/bin/env python3
"""Recreate the fixed EchoNext cohorts for the label-efficiency experiment."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd

from ecg_cast.data.echonext import write_signals
from ecg_cast.data.stratification import stratify
from ecg_cast.data.verification import input_receipt_path, require_verified_inputs, verify_data
from ecg_cast.paths import CONFIGS

SPEC = json.loads((CONFIGS / 'label_efficiency/echonext.json').read_text())
PAPER_COHORT_SEED = SPEC['sampling']['paper_cohort_seed']
LABELS = SPEC['outcomes']
SPLITS = {'train': 'train', 'validation': 'val', 'test': 'test'}
METADATA = 'echonext_metadata_100k.csv'
AGE_LABELS = ('<20', '20-40', '40-60', '60-80', '>=80')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def persist(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Existing file differs from the prepared file: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(payload)
    temporary.replace(path)


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def numpy_bytes(arrays):
    buffer = BytesIO()
    if isinstance(arrays, dict):
        np.savez(buffer, **arrays)
    else:
        np.save(buffer, arrays, allow_pickle=False)
    return buffer.getvalue()


def archived_subset_bytes(rows):
    """Match the original S4 ZIP headers while preserving the same NPY payloads."""
    data = bytearray(numpy_bytes(rows))
    with zipfile.ZipFile(BytesIO(data)) as archive:
        cursor = archive.start_dir
        for entry in archive.infolist():
            start = entry.header_offset
            if data[start:start + 4] != b'PK\x03\x04' or data[cursor:cursor + 4] != b'PK\x01\x02':
                raise ValueError('Unexpected NumPy archive structure')
            # The S4 archive recorded ordinary sizes alongside the ZIP64 extra field.
            struct.pack_into('<H', data, start + 4, 20)
            struct.pack_into('<II', data, start + 18, entry.compress_size, entry.file_size)
            data[cursor + 4] = 20
            struct.pack_into('<H', data, cursor + 6, 20)
            lengths = struct.unpack_from('<HHH', data, cursor + 28)
            cursor += 46 + sum(lengths)
    return bytes(data)


def read_pools(path):
    df = pd.read_csv(path, usecols=['split', 'ecg_key', 'patient_key',
                                  'age_at_ecg', 'sex', *LABELS])
    pools = {split: df.loc[df['split'].eq(release)].reset_index(drop=True)
             for split, release in SPLITS.items()}
    patients = [set(pool['patient_key']) for pool in pools.values()]
    if (any(pool.empty or pool['patient_key'].isna().any() or not pool['ecg_key'].is_unique
            or not np.isin(pool[LABELS].to_numpy(), (0, 1)).all() for pool in pools.values())
            or any(a & b for i, a in enumerate(patients) for b in patients[i+1:])
            or len(patients[-1]) != len(pools['test'])):
        raise ValueError('The release pools are missing, invalid, or overlap by patient')
    return pools


def deduplicate(pool):
    chosen = pool.sample(frac=1, random_state=PAPER_COHORT_SEED).drop_duplicates('patient_key', keep='first')
    ages = chosen['age_at_ecg'].to_numpy()
    if not np.isfinite(ages).all():
        raise ValueError('Missing age in the selected patient pool')
    bins = np.searchsorted([20, 40, 60, 80], ages, side='right')
    sex = np.where(chosen['sex'].eq('male'), 'male', 'female')
    strata = [[gender, AGE_LABELS[age], *(label for label, positive in zip(LABELS, row) if positive)]
              for gender, age, row in zip(sex, bins, chosen[LABELS].to_numpy())]
    classes = np.unique([category for row in strata for category in row])
    return chosen.index.to_numpy(dtype=np.int64), strata, classes


def select(patients, strata, classes, denominator):
    fraction = 1 / denominator
    offsets = stratify(strata, classes, [fraction, 1 - fraction],
                       random_seed=SPEC['sampling']['stratifier_seed'])[0]
    return np.sort(patients[offsets])


def rebuild(pools, output=None, *, verify=True):
    full_counts = {name: len(frame) for name, frame in pools.items()}
    if verify and full_counts != SPEC['source_split_records']:
        raise ValueError('The released split sizes differ from the archived study')
    stratify = {name: deduplicate(pools[name]) for name in ('train', 'validation')}
    offsets = {'train': 0, 'validation': len(pools['train']),
               'test': len(pools['train']) + len(pools['validation'])}
    test = np.arange(offsets['test'], offsets['test'] + len(pools['test']), dtype=np.int64)
    targets = np.asfortranarray(np.concatenate([pools[name][LABELS].to_numpy(dtype=np.float32)
                                             for name in SPLITS]))
    shared = {'classes.json': json_bytes(LABELS), 'targets.npy': numpy_bytes(targets)}
    for filename, content in shared.items():
        if verify and hashlib.sha256(content).hexdigest() != SPEC['foundation_shared_files_sha256'][filename]:
            raise ValueError(f'Rebuilt foundation {filename} differs from the archived file')
        if output is not None:
            persist(output / 'foundation-data' / filename, content)

    cases = {}
    for tag, spec in SPEC['cohorts'].items():
        denominator = int(tag[3:])
        local = {split: select(*patient_data, denominator)
                 for split, patient_data in stratify.items()}
        # The foundation pack stores split arrays in test, train, validation order.
        global_rows = {'test': test, **{name: rows + offsets[name] for name, rows in local.items()}}
        s4_data = archived_subset_bytes(local)
        foundation_data = numpy_bytes(global_rows)
        counts = {name: len(rows) for name, rows in global_rows.items()}
        selection = {'records': counts,
                     'subset_sha256': hashlib.sha256(s4_data).hexdigest(),
                     'splits_sha256': hashlib.sha256(foundation_data).hexdigest()}
        if verify and (counts != {'train': spec['train_records'], 'validation': spec['validation_records'],
                                  'test': SPEC['test_records']}
                       or selection['subset_sha256'] != spec['subset_sha256']
                       or selection['splits_sha256'] != spec['foundation_splits_sha256']):
            raise ValueError(f'Prepared membership differs from the fixed cohort for {tag}')
        for name, rows in local.items():
            values = pools[name].iloc[rows]
            if not values['patient_key'].is_unique:
                raise ValueError(f'Repeated patient in {tag} {name}')
            if verify and not values[LABELS].nunique().eq(2).all():
                raise ValueError(f'Undefined training or validation AUROC in {tag} {name}')
        cases[tag] = selection
        if output is not None:
            persist(output / 's4/subsets' / f'{tag}.npz', s4_data)
            persist(output / 'foundation-data' / tag / 'splits.npz', foundation_data)
    return cases


def link_file(path, target):
    if path.is_symlink() and path.resolve() == target.resolve():
        return
    path.symlink_to(target.resolve(strict=True))


def pack_waveforms(raw, output, counts):
    path = output / 'signals.npy'
    if path.exists():
        raise FileExistsError(f'Waveform pack already exists without a preparation receipt: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npy')
    if temporary.exists():
        raise FileExistsError(f'Another waveform pack is in progress or was interrupted: {temporary}')
    files = {split: raw / f'EchoNext_{tag}_waveforms.npy' for split, tag in SPLITS.items()}
    try:
        write_signals(temporary, files, {split: counts[split] for split in SPLITS})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_waveforms(raw, output, cohorts):
    manifest = output / 's4' / 'manifests' / 'expected_inputs.json'
    reports = output / 's4' / 'reports'
    persist(manifest, json_bytes({'schema_version': 1, 'files': SPEC['raw_inputs']}))
    for include_test in (False, True):
        path = input_receipt_path(reports, 'echonext', include_test=include_test)
        if path.is_file() and json.loads(path.read_text()).get('state') == 'verified':
            receipt = require_verified_inputs(path, 'echonext', include_test, manifest_path=manifest)
            if Path(receipt['data_root']) != raw:
                raise ValueError('The existing waveform receipt belongs to another release directory')
        else:
            path = input_receipt_path(reports, 'echonext', include_test=include_test, allow_legacy=False)
            receipt = verify_data(raw, manifest, path, 'echonext', include_test=include_test)
        if receipt['state'] != 'verified':
            raise ValueError(f'Release verification failed. See {path}.')
    s4_data = output / 's4-input'
    s4_data.mkdir(exist_ok=True)
    link_file(s4_data / 'raw', raw)

    data = output / 'foundation-data'
    pack_receipt = data / 'native-pack.json'
    if pack_receipt.exists():
        saved = json.loads(pack_receipt.read_text())
        if saved != pack_identity(data):
            raise ValueError('Packed waveform identity changed')
    else:
        pack_waveforms(raw, data, SPEC['source_split_records'])
        persist(pack_receipt, json_bytes(pack_identity(data)))
    for subset, selection in cohorts.items():
        directory = data / subset
        for name in ('classes.json', 'targets.npy', 'signals.npy'):
            link_file(directory / name, data / name)
        persist(directory / 'data_receipt.json', json_bytes({
            'state': 'verified', 'task': 'echonext', 'subset': subset,
            'source_hz': SPEC['source_hz'], 'targets': LABELS,
            'original_label_indices': SPEC['outcome_indices'],
            'released_metadata_sha256': SPEC['raw_inputs'][0]['sha256'],
            'native_pack_receipt_sha256': digest(pack_receipt), **selection,
        }))


def pack_identity(data):
    path = data / 'signals.npy'
    stat = path.stat()
    return {'shape': list(np.load(path, mmap_mode='r', allow_pickle=False).shape),
            'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino,
            'device': stat.st_dev}


def smoke_test():
    parts = []
    for split, size in zip(SPLITS.values(), (512, 256, 64)):
        for index in range(size):
            patient = index // 2 if split == 'train' else index
            parts.append({'split': split, 'ecg_key': f'{split}e{index}',
                          'patient_key': f'{split}p{patient}', 'age_at_ecg': 18 + patient % 70,
                          'sex': ('male', 'female')[patient % 2],
                          **{label: (patient + i) % (3 + i) == 0 for i, label in enumerate(LABELS)}})
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        frame = pd.DataFrame(parts)
        frame.to_csv(root / METADATA, index=False)
        pools = read_pools(root / METADATA)
        first = rebuild(pools, root, verify=False)
        assert first == rebuild(pools, root, verify=False)
        assert len(first) == 8 and all(item['records']['test'] == 64 for item in first.values())
        assert first['1of001']['records'] == dict(train=256, validation=256, test=64)
        for split in SPLITS.values():
            waveform = np.zeros((1, 1, 2500, 12), dtype=np.float64)
            waveform[0, 0, :, 0] = ord(split[0])
            np.save(root / f'EchoNext_{split}_waveforms.npy', waveform, allow_pickle=False)
        pack_waveforms(root, root / 'tiny', dict(train=1, validation=1, test=1))
        packed = np.load(root / 'tiny' / 'signals.npy', mmap_mode='r', allow_pickle=False)
        assert packed.dtype == np.float32
        np.testing.assert_array_equal(packed[:, 0, 0], [ord(split[0]) for split in SPLITS.values()])
    print('Synthetic smoke passed for deterministic subsets, patient isolation and waveform layout.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='Directory containing the four official release files')
    parser.add_argument('--output', type=Path, help='Private workspace for generated cohorts and runtime assets')
    parser.add_argument('--prepare-waveforms', action='store_true', help='Verify release waveforms and build a shared 9.9 GB array')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args(argv)
    if args.smoke_test:
        smoke_test()
        return
    if args.raw_dir is None or (args.prepare_waveforms and args.output is None):
        parser.error('--raw-dir is required and --prepare-waveforms also requires --output')
    raw = args.raw_dir.resolve()
    expected_metadata = next(item['sha256'] for item in SPEC['raw_inputs'] if item['relative_path'] == METADATA)
    if digest(raw / METADATA) != expected_metadata:
        raise ValueError('EchoNext metadata differs from the archived 1.1.1 metadata')
    output = args.output.resolve() if args.output else None
    cohorts = rebuild(read_pools(raw / METADATA), output)
    if args.prepare_waveforms:
        prepare_waveforms(raw, output, cohorts)
    if output is not None:
        persist(output / 'cohorts.json', json_bytes(cohorts))
    print(json.dumps(cohorts, indent=2))


if __name__ == '__main__':
    main()
