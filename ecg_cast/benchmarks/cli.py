#!/usr/bin/env python3
"""Bind verified inputs to the Reality Check comparator configurations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from ecg_cast.paths import ROOT

from .runtime import digest, read_json

CONFIG = ROOT / 'configs/benchmarks/comparators'
SPEC = read_json(CONFIG / 'experiment.json')
COHORTS = read_json(ROOT / 'configs/benchmarks/data/cohorts.json')['datasets']
FOUNDATION = ('ecg_cpc', 'ecg_jepa', 'ecg_founder')
MODELS = ('s4', 'net1d', *FOUNDATION)


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')


def asset(bindings, key, base, directory=False):
    value = bindings.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f'Set the {key!r} path in the input bindings')
    path = (base / Path(value).expanduser()).resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f'Missing {"directory" if directory else "file"} for {key!r}: {path}')
    return path


def materialize(path, content):
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise ValueError(f'Frozen staged file differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


def checked_checkout(path, commit):
    observed = subprocess.check_output(
        ['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.PIPE,
    ).strip()
    if observed != commit:
        raise ValueError(f'Expected upstream commit {commit}, got {observed}')
    return path / 'code'


def processed(root):
    return root if (root / 'classes.json').is_file() else root / 'processed'


def model_config(spec, task, model, seed):
    cohort = COHORTS['ptbxl' if task == 'ptbxl_all' else task]
    task_settings = spec['tasks'][task]
    config = {**spec['training'], 'task': task, 'model': model, 'seed': seed,
              'source_hz': cohort['source_hz'], 'expected_records': cohort['split_sizes'],
              'waveform_format': task_settings.get('waveform_format', 'numpy')}
    if model in FOUNDATION:
        config.update(spec['foundation_assets'][model],
                      input_receipt_sha256=task_settings['input_receipt_sha256'],
                      upstream_source_sha256=spec['upstream_source_sha256'])
    else:
        defaults = spec['supervised']
        config.update({key: value for key, value in defaults.items() if key != 'models'})
        config.update(defaults['models'][model])
        if model == 's4' and task == 'ptbxl_all':
            config.update(require_evaluation_cache=True, expected_outputs=cohort['targets'])
        if model == 'net1d':
            schedule = spec['net1d_logit_sanitation_start_epoch']
            config['logit_sanitation_start_epoch'] = schedule.get(str(seed), {}).get(task)
    return config


def bind_run(args, spec, bindings, base, upstream):
    task_bindings = bindings['tasks'][args.task]
    config = model_config(spec, args.task, args.model, args.seed)
    data = asset(task_bindings, 'data_root', base, directory=True)
    receipt = asset(task_bindings, 'input_receipt', base)
    receipt_data = read_json(receipt)
    if receipt_data.get('state') != 'verified':
        raise ValueError(f'Input receipt is not verified: {receipt}')
    if receipt_data.get('task', args.task) != args.task:
        raise ValueError(f'Input receipt has the wrong task: {receipt}')
    if receipt_data.get('source_hz', config['source_hz']) != config['source_hz']:
        raise ValueError(f'Input receipt has the wrong native sampling rate: {receipt}')
    config.update(data_root=str(data), input_receipt=str(receipt))
    if args.model == 's4' and args.task == 'ptbxl_all':
        for name, sha in spec['ptbxl_native_pack_sha256'].items():
            require_digest(processed(data) / name, sha)
    required_data = ('classes.json', 'targets.npy', 'splits.npz')
    if any(not (processed(data) / name).is_file() for name in required_data):
        raise ValueError(f'The prepared dataset is incomplete: {data}')

    harness = 'supervised'
    if args.model in FOUNDATION:
        harness = 'foundation'
        for relative, sha in config['upstream_source_sha256'].items():
            require_digest(upstream / relative, sha)
        weights = bindings['weights'][args.model]
        checkpoint = asset(weights, 'checkpoint', base)
        require_digest(checkpoint, config['checkpoint_sha256'])
        actual_receipt = digest(receipt)
        frozen_receipt = config['input_receipt_sha256']
        if actual_receipt != frozen_receipt and not args.allow_relocated_receipt:
            raise ValueError('Receipt digest differs. Supply the original receipt or explicitly allow a relocated receipt.')
        config.update(upstream_dir=str(upstream), checkpoint_path=str(checkpoint),
                      input_receipt_sha256=actual_receipt)
        if args.model == 'ecg_cpc':
            author_config = asset(weights, 'config', base)
            require_digest(author_config, config['config_sha256'])
            metadata = processed(asset(weights, 'ptbxl_metadata', base, directory=True))
            if any(not (metadata / name).is_file() for name in ('classes.json', 'targets.npy')):
                raise ValueError(f'CPC PTB-XL metadata is incomplete: {metadata}')
            config.update(config_path=str(author_config), cpc_metadata_source=str(metadata))
    return harness, config


def command_env(run_dir, config, cuda_home, upstream, gpu):
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH')))),
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               MKL_NUM_THREADS='4')
    if upstream is not None:
        env['ECG_CAST_COMPARATOR_SOURCE'] = str(upstream.parent)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = gpu
    if config['model'] == 'net1d':
        env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if config['model'] == 's4' and config['task'] == 'ptbxl_all':
        env.update(NUMPY_MADVISE_HUGEPAGE='0')
    cache = run_dir / '.runtime' / 'keops-cache'
    cache.mkdir(parents=True, exist_ok=True)
    env['KEOPS_CACHE_FOLDER'] = str(cache)
    if cuda_home:
        cuda_home = cuda_home.expanduser().resolve()
        if not (cuda_home / 'include').is_dir():
            raise ValueError(f'CUDA toolkit headers missing under {cuda_home}')
        env.update(CUDA_HOME=str(cuda_home), CUDA_PATH=str(cuda_home))
        libraries = [str(cuda_home / name) for name in ('lib64', 'lib') if (cuda_home / name).is_dir()]
        for key in ('LD_LIBRARY_PATH', 'LIBRARY_PATH'):
            env[key] = os.pathsep.join(libraries + ([env[key]] if env.get(key) else []))
        for key in ('CPATH', 'CPLUS_INCLUDE_PATH'):
            env[key] = os.pathsep.join([str(cuda_home / 'include')] + ([env[key]] if env.get(key) else []))
    return env


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('prepare', 'prepare-echonext'):
        if argv[0] == 'prepare':
            from .prepare import main as prepare
        else:
            from .prepare_echonext import main as prepare
        return prepare(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'train', 'evaluate'))
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--task', choices=SPEC['tasks'], required=True)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=SPEC['training']['seed'])
    parser.add_argument('--cuda-home', type=Path, default=os.environ.get('CUDA_HOME'))
    parser.add_argument('--allow-relocated-receipt', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='best.pt from a completed run with its saved validation history')
    parser.add_argument('--gpu', help='CUDA device number or UUID')
    args = parser.parse_args(argv)
    if args.resume and args.action != 'train':
        parser.error('--resume requires train')
    if args.checkpoint and args.action != 'evaluate':
        parser.error('--checkpoint requires evaluate')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 2**32 - 1')
    try:
        bindings_file = args.inputs.expanduser().resolve(strict=True)
        bindings = read_json(bindings_file)
        base = bindings_file.parent
        upstream = (checked_checkout(asset(bindings, 'upstream', base, directory=True), SPEC['commit'])
                    if args.model != 's4' else None)
        harness, config = bind_run(args, SPEC, bindings, base, upstream)
        run_dir = args.run_dir.expanduser().resolve()
        if args.checkpoint and run_dir == args.checkpoint.expanduser().absolute().parent.resolve():
            parser.error('Choose a separate output directory for replaying a saved checkpoint')
        config_path = run_dir / '.runtime' / 'bound-config.json'
        materialize(config_path, (json.dumps(config, indent=2, sort_keys=True) + '\n').encode())
        if args.action == 'check':
            print(json.dumps({'model': args.model, 'task': args.task, 'harness': harness,
                              'config': str(config_path), 'workspace': str(run_dir),
                              'state': 'inputs_bound'}))
            return
        module = {'foundation': 'foundation_train', 'supervised': 'supervised'}[harness]
        command = [sys.executable, '-B', '-u', '-m', f'ecg_cast.benchmarks.{module}', args.action,
                   '--config', str(config_path), '--run-dir', str(run_dir)]
        if args.checkpoint:
            command.extend(['--checkpoint', str(args.checkpoint.expanduser().absolute())])
        if args.resume:
            command.append('--resume')
        env = command_env(run_dir, config, args.cuda_home, upstream, args.gpu)
        subprocess.run(command, env=env, check=True)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
