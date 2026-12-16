#!/usr/bin/env python3
"""Prepare, train and evaluate the EchoNext label-efficiency study."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from ecg_cast.benchmarks.cli import FOUNDATION, SPEC as COMPARATORS, model_config
from ecg_cast.data.verification import input_receipt_path, require_verified_inputs
from ecg_cast.paths import ROOT
from ecg_cast.training.recipe import s4_recipe

from .prepare import LABELS, PAPER_COHORT_SEED, SPEC, digest, json_bytes, pack_identity, persist

S4 = tuple(SPEC['s4_arms'])
MODELS = (*S4, *FOUNDATION)
BUDGETS = tuple(SPEC['cohorts'])


def load(path):
    return json.loads(path.read_text())


def require_digest(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f'Expected the archived SHA-256 for {path}')


def path_binding(inputs, key, base, *, directory=False):
    raw = inputs.get(key)
    if not isinstance(raw, str) or not raw:
        raise ValueError(f'Missing input binding {key!r}')
    path = (base / Path(raw).expanduser()).resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f'Missing input {key!r} at {path}')
    return path


def plan(model=None, budget=None, seed=SPEC['seed']):
    jobs = []
    for arm in (model,) if model else MODELS:
        for tag in (budget,) if budget else BUDGETS:
            cohort = SPEC['cohorts'][tag]
            jobs.append({'model': arm, 'budget': tag, 'seed': seed,
                         'cohort_seed': PAPER_COHORT_SEED, 'epochs': SPEC['epochs'],
                         'train_records': cohort['train_records'], 'validation_records': cohort['validation_records'],
                         'test_records': SPEC['test_records'], 'outcomes': LABELS})
    return jobs


def seeded_directory(work, name, seed):
    directory = work / name
    # Retain the original paths for existing seed-42 workspaces.
    return directory if seed == SPEC['seed'] else directory / f'seed{seed}'


def check_cohort(work, budget):
    config = SPEC['cohorts'][budget]
    cohort = load(work / 'cohorts.json')[budget]
    expected = {'records': {'train': config['train_records'], 'validation': config['validation_records'],
                            'test': SPEC['test_records']},
                'subset_sha256': config['subset_sha256'],
                'splits_sha256': config['foundation_splits_sha256']}
    if cohort != expected:
        raise ValueError(f'Prepared inputs differ from the fixed cohort for {budget}')
    require_digest(work / 's4/subsets' / f'{budget}.npz', expected['subset_sha256'])
    require_digest(work / 'foundation-data' / budget / 'splits.npz', expected['splits_sha256'])
    return cohort


def s4_config(work, model, budget, bindings, base, gpu, seed, cohort, *, bind_weights=True):
    s4_workspace = work / 's4'
    manifest = s4_workspace / 'manifests' / 'expected_inputs.json'
    data = work / 's4-input'
    for include_test in (False, True):
        path = input_receipt_path(s4_workspace / 'reports', 'echonext', include_test=include_test)
        receipt = require_verified_inputs(path, 'echonext', include_test, manifest_path=manifest)
        if (data / 'raw').resolve() != Path(receipt['data_root']):
            raise ValueError('S4 waveform inputs no longer match the verified release location')
    cfg = s4_recipe("echonext", SPEC['s4_arms'][model], seed=seed)
    name = f'echonext_scaling_{model}_{budget}_seed{seed}'
    cfg.update(name=name, seed=seed, cohort_seed=PAPER_COHORT_SEED, gpu=gpu,
               data_root=str(data), all_data_root=str(work), labels=LABELS, subset_file=f'subsets/{budget}.npz',
               tensorboard_root=str(work / 'tensorboard' / model),
               subset_sha256=cohort['subset_sha256'],
               label_fraction=1 / int(budget[3:]))
    if model == 's4_mimic_e20' and bind_weights:
        initial = cfg['initial_checkpoint']
        checkpoint = (path_binding(bindings, 'mimic_e20', base) if 'mimic_e20' in bindings
                       else (ROOT / initial['path']).resolve())
        require_digest(checkpoint, initial['sha256'])
        initial['path'] = str(checkpoint)
    return cfg, s4_workspace / 'runs' / name


def foundation_config(work, model, budget, bindings, base, cohort, seed):
    cfg = model_config(COMPARATORS, 'echonext', model, seed)
    cfg['echonext_scaling_labels'] = LABELS
    packed = work / 'foundation-data'
    folder = packed / budget
    receipt = folder / 'data_receipt.json'
    saved = load(receipt)
    if (saved.get('state') != 'verified' or saved.get('targets') != LABELS
            or any(saved.get(key) != value for key, value in cohort.items())):
        raise ValueError(f'The prepared foundation receipt differs for {budget}')
    pack_receipt = packed / 'native-pack.json'
    require_digest(pack_receipt, saved['native_pack_receipt_sha256'])
    if (folder / 'signals.npy').resolve() != packed / 'signals.npy' or load(pack_receipt) != pack_identity(packed):
        raise ValueError('Prepared waveform identity differs from the verified reconstruction')
    for name, expected in SPEC['foundation_shared_files_sha256'].items():
        require_digest(folder / name, expected)

    upstream = path_binding(bindings, 'upstream', base, directory=True)
    revision = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != COMPARATORS['commit']:
        raise ValueError(f'Expected pinned Reality Check revision {COMPARATORS["commit"]}')
    source = upstream / 'code'
    for relative, expected in cfg['upstream_source_sha256'].items():
        require_digest(source / relative, expected)
    weights = bindings.get('weights', {}).get(model, {})
    checkpoint = path_binding(weights, 'checkpoint', base)
    require_digest(checkpoint, cfg['checkpoint_sha256'])
    cfg.update(seed=seed, cohort_seed=PAPER_COHORT_SEED, data_root=str(folder), input_receipt=str(receipt),
               input_receipt_sha256=digest(receipt), expected_records=cohort['records'],
               upstream_dir=str(source), checkpoint_path=str(checkpoint))
    if model == 'ecg_cpc':
        author_config = path_binding(weights, 'config', base)
        require_digest(author_config, cfg['config_sha256'])
        metadata = path_binding(weights, 'ptbxl_metadata', base, directory=True)
        if not (metadata / 'classes.json').is_file():
            metadata /= 'processed'
        if len(load(metadata / 'classes.json')) != 71 or not (metadata / 'targets.npy').is_file():
            raise ValueError('ECG-CPC requires the reconstructed 71-label PTB-XL metadata pack')
        cfg.update(config_path=str(author_config), cpc_metadata_source=str(metadata))
    directory = seeded_directory(work, 'runs', seed)
    return cfg, directory / model / budget


def run_job(work, model, config, run, resume, gpu, *, evaluate_only=False, smoke=False):
    run.mkdir(parents=True, exist_ok=True)
    with (run / '.launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = run / 'status.json'
        status = load(status_path) if status_path.is_file() else {}
        if status.get('state') == 'complete':
            receipt = load(run / 'test_metrics.json')
            if (status['epoch'] != (1 if smoke else SPEC['epochs'])
                    or receipt['selected_epoch'] != status['best_epoch']
                    or receipt['selection_uses_test'] is not False):
                raise ValueError(f'Unexpected existing test result for {run.name}')
            print(json.dumps({'reused': run.name, 'selected_epoch': receipt['selected_epoch'],
                              'test_macro_auroc': receipt['macro_auroc']}), flush=True)
            return
        command = [sys.executable, '-B', '-u', '-m']
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (str(ROOT), os.environ.get('PYTHONPATH'))))}
        if model in S4:
            if evaluate_only:
                completed = run / 'epochs' / f"{SPEC['epochs']:03d}" / 'checkpoint.pt'
                if not completed.is_file() or not (run / 'best.pt').is_file():
                    raise ValueError(f'Final evaluation requires completed training for {run.name}')
                from ecg_cast.training.downstream import evaluate_checkpoint

                cfg = {**load(config), 'gpu': gpu}
                evaluate_checkpoint(cfg, run / 'best.pt', run, 'test', workspace=work / 's4', run=run)
                return
            cmd = [*command, 'ecg_cast.training.downstream', '--config', str(config),
                   '--run-dir', str(run), '--workspace', str(work / 's4')]
            if resume:
                cmd.append('--resume')
            if smoke:
                cmd.append('--smoke')
            subprocess.run(cmd, env=env, check=True)
            return
        env.update({'CUDA_VISIBLE_DEVICES': str(gpu),
               'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
               'MKL_NUM_THREADS': '4', 'NUMBA_NUM_THREADS': '1',
               'KEOPS_CACHE_FOLDER': str(work / 'keops-cache')})
        if status.get('state') not in ('training_complete', 'evaluating_test'):
            if evaluate_only:
                raise ValueError(f'Final evaluation requires completed training for {run.name}')
            cmd = [*command, 'ecg_cast.benchmarks.foundation_train', 'train',
                   '--config', str(config), '--run-dir', str(run)]
            if resume:
                cmd.append('--resume')
            subprocess.run(cmd, env=env, check=True)
        cmd = [*command, 'ecg_cast.benchmarks.foundation_train', 'evaluate',
               '--config', str(config), '--run-dir', str(run)]
        subprocess.run(cmd, env=env, check=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'prepare':
        from .prepare import main as prepare
        return prepare(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'train', 'evaluate'))
    parser.add_argument('--model', choices=MODELS)
    parser.add_argument('--budget', choices=BUDGETS)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--inputs', type=Path, help='Local bindings relative to this JSON file')
    parser.add_argument('--seed', type=int, choices=SPEC['sampling']['training_seeds'],
                        default=SPEC['seed'], help='Training seed (default: %(default)s)')
    parser.add_argument('--gpu', default='0', help='CUDA device number or UUID')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--smoke', action='store_true',
                      help='Exercise training, validation, and test export for one S4 cohort')
    args = parser.parse_args(argv)
    if args.resume and (args.action != 'train' or not (args.model and args.budget)):
        parser.error('--resume requires a single training job (--model and --budget)')
    if args.smoke and (args.action != 'train' or args.model not in S4 or not args.budget):
        parser.error('--smoke requires train, an S4 model, and --budget')
    jobs = plan(args.model, args.budget, args.seed)
    if args.action == 'plan':
        print(json.dumps(jobs, indent=2))
        return
    if args.workspace is None:
        parser.error('--workspace is required for check, train, and evaluate')
    work = args.workspace.resolve()
    bindings_path = args.inputs.resolve() if args.inputs else Path.cwd() / 'inputs.local.json'
    bindings = load(bindings_path) if args.inputs else {}
    for job in jobs:
        model, budget, seed = job['model'], job['budget'], job['seed']
        cohort = check_cohort(work, budget)
        saved_s4_evaluation = model in S4 and args.action == 'evaluate'
        if model in S4:
            cfg, run = s4_config(work, model, budget, bindings, bindings_path.parent,
                                 args.gpu, seed, cohort, bind_weights=not saved_s4_evaluation)
        else:
            cfg, run = foundation_config(work, model, budget, bindings, bindings_path.parent,
                                         cohort, seed)
        configs = seeded_directory(work, 'configs', seed)
        if args.smoke:
            run = run.with_name(f'{run.name}-smoke')
            cfg['name'] += '-smoke'
        config_path = configs / model / (f'{budget}-smoke.json' if args.smoke else f'{budget}.json')
        if args.action in ('train', 'evaluate'):
            if saved_s4_evaluation:
                config_path = run / 'config.json'
            elif not (run / 'test_metrics.json').is_file():
                persist(config_path, json_bytes(cfg))
            run_job(work, model, config_path, run, args.resume, args.gpu,
                    evaluate_only=args.action == 'evaluate', smoke=args.smoke)
        else:
            print(json.dumps({**job, 'state': 'verified', 'run_directory': str(run)}), flush=True)


if __name__ == '__main__':
    main()
