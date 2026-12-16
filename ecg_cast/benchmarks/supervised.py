"""Train the supervised S4 and Net1D comparators on the frozen benchmark inputs."""

import argparse
import hashlib
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import InputData
from .metrics import aggregate_windows, bootstrap, recording_metrics
from .runtime import (digest, evaluation_checkpoint, export_predictions,
                      read_json, save_history, write_json)


def load_model(config, outputs, run):
    if config['model'] == 's4':
        from ecg_cast.models.s4 import create_model

        return create_model(outputs, cache_dir=run / '.runtime',
                            window_samples=int(config['model_hz'] * config['window_seconds']),
                            setup_cuda=not bool(os.environ.get('CUDA_HOME')))
    from .net1d_model import build_model

    return build_model(outputs)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)}


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'], device)


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def link_selected(run, best_epoch):
    name = f'epoch{best_epoch:03d}.pt'
    selected = run / 'selected' / name
    if not selected.is_file():
        raise ValueError('The selected checkpoint recorded by training is missing')
    temporary = run / '.best.pt.tmp'
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(selected.relative_to(run))
    temporary.replace(run / 'best.pt')
    for previous in selected.parent.glob('epoch*.pt'):
        if previous != selected:
            previous.unlink()


def forward(model, inputs, recover):
    if recover:
        inputs[torch.isnan(inputs)] = 0
    logits = model(inputs)
    if recover:
        nonfinite = torch.count_nonzero(~torch.isfinite(logits.detach()))
        return torch.nan_to_num(logits, nan=0.0), nonfinite
    return logits, None


def use_recovery(config, split, epoch):
    start = config.get('logit_sanitation_start_epoch')
    # Test uses the completed run's numerical policy, even when an earlier epoch won.
    return start is not None and (split == 'test' or epoch >= start)


def mixed_precision(config):
    return config['precision'] == '16-mixed'


def data_loader(data, split, config):
    return data.loader(split, config['batch_size'], config['workers'])


@torch.no_grad()
def predict(model, data, split, device, config, epoch):
    model.eval()
    probabilities, labels, rows, starts = [], [], [], []
    recover = use_recovery(config, split, epoch)
    nonfinite_sum = torch.zeros((), device=device, dtype=torch.long) if recover else None
    loader = data_loader(data, split, config)
    for x, y, row, start in loader:
        with torch.autocast('cuda', dtype=torch.float16, enabled=mixed_precision(config)):
            logits, nonfinite = forward(model, x.to(device), recover)
        if recover:
            nonfinite_sum += nonfinite
        elif not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite prediction logits')
        # The S4 runner applies sigmoid on CUDA. Net1D moves logits to CPU FP32 first.
        scores = logits.cpu().float().sigmoid() if mixed_precision(config) else logits.sigmoid().cpu()
        probabilities.append(scores.numpy())
        labels.append(y.numpy())
        rows.append(row.numpy())
        starts.append(start.numpy())

    starts = np.concatenate(starts)
    windows = np.concatenate(probabilities)
    targets, average, offsets = aggregate_windows(data, split, windows, np.concatenate(labels),
                                                  np.concatenate(rows), starts, batched_mean=True)
    metrics = recording_metrics(data, targets, average)
    metrics.update(selected_epoch=epoch, aggregation='mean_of_complete_nonoverlapping_sigmoid_probabilities')
    if recover:
        metrics['raw_nonfinite_logits'] = int(nonfinite_sum.item())
    return metrics, targets, average, {'crop_probabilities': windows, 'raw_crop_starts': starts,
                                       'crop_offsets': offsets}


def store_predictions(run, split, data, epoch, result):
    metrics, targets, probabilities, crops = result
    export_predictions(run, split, data, epoch, targets, probabilities, **crops)
    write_json(run / f'{split}_metrics.json', metrics)


def train_epoch(model, data, device, config, epoch, optimizer, scheduler, scaler):
    model.train()
    total, count, steps = 0., 0, 0
    plan = hashlib.sha256()
    recover = use_recovery(config, 'train', epoch)
    nonfinite_sum = torch.zeros((), device=device, dtype=torch.long) if recover else None
    for x, y, row, start in data_loader(data, 'train', config):
        plan.update(row.numpy().tobytes())
        plan.update(start.numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=mixed_precision(config)):
            logits, nonfinite = forward(model, x.to(device), recover)
            loss = F.binary_cross_entropy_with_logits(logits, y.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        if recover:
            nonfinite_sum += nonfinite
        if scaler is None:
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        steps += 1
        total += float(loss.detach()) * len(x)
        count += len(x)
    expected_steps = len(data.rows['train']) // config['batch_size']
    if not count or steps != expected_steps or count != steps * config['batch_size']:
        raise ValueError('The training loader did not drop the incomplete batch')
    row = {'train_records': count, 'train_bce': total / count, 'sample_crop_plan_sha256': plan.hexdigest()}
    if recover:
        row['train_raw_nonfinite_logits'] = int(nonfinite_sum.item())
    return steps, row


def train(config, run, data, device, resume):
    seed_all(config['seed'])
    model = load_model(config, len(data.classes), run).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    scaler = torch.amp.GradScaler('cuda') if mixed_precision(config) else None
    last = run / 'last.pt'
    if resume != last.is_file():
        raise ValueError('Use --resume when continuing training in this run directory')
    best, best_epoch, step, history = -float('inf'), 0, 0, []
    if resume:
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise ValueError('The saved training recipe differs from the requested recipe')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if scaler is not None:
            scaler.load_state_dict(state['scaler'])
        best, best_epoch, step, history = state['best'], state['best_epoch'], state['global_step'], state['history']
        link_selected(run, best_epoch)
        save_history(run, history)
        restore_rng(state['rng'], device)

    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    for epoch in range(len(history) + 1, config['epochs'] + 1):
        if stop:
            break
        start = time.monotonic()
        steps, row = train_epoch(model, data, device, config, epoch, optimizer, scheduler, scaler)
        step += steps
        result = predict(model, data, 'validation', device, config, epoch)
        metrics = result[0]
        score = metrics['macro_auroc']
        improved = score > best
        if improved:
            best, best_epoch = score, epoch
            save_checkpoint(run / 'selected' / f'epoch{epoch:03d}.pt',
                            {'model': model.state_dict(), 'epoch': epoch, 'score': score, 'config': config})
        row.update(epoch=epoch, global_step=step, validation_macro_auroc=score,
                   validation_average_precision=metrics['macro_average_precision'],
                   validation_bce=metrics['recording_bce'], lr=optimizer.param_groups[0]['lr'],
                   best_epoch=best_epoch, best_macro_auroc=best, seconds=time.monotonic() - start)
        if 'raw_nonfinite_logits' in metrics:
            row['validation_raw_nonfinite_logits'] = metrics['raw_nonfinite_logits']
        history.append(row)
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scheduler': scheduler.state_dict(), 'epoch': epoch, 'global_step': step,
                 'best': best, 'best_epoch': best_epoch, 'history': history,
                 'config': config, 'rng': rng_state(device)}
        if scaler is not None:
            state['scaler'] = scaler.state_dict()
        save_checkpoint(last, state)
        if improved:
            link_selected(run, epoch)
            store_predictions(run, 'validation', data, epoch, result)
        save_history(run, history)
        write_json(run / 'status.json', {'state': 'training', 'epoch': epoch,
                   'epochs': config['epochs'], 'best_epoch': best_epoch, 'best_macro_auroc': best})
        print(f'epoch {epoch} / {config["epochs"]} validation AUROC {score:.6f}', flush=True)
    completed = len(history)
    write_json(run / 'status.json', {'state': 'training_complete' if completed == config['epochs'] else 'stopped',
               'epoch': completed, 'epochs': config['epochs'], 'best_epoch': best_epoch,
               'best_macro_auroc': best if np.isfinite(best) else None})


def test(config, run, data, device, selected_path):
    path, winner = evaluation_checkpoint(run, selected_path, config['epochs'])
    selected = torch.load(path, map_location='cpu', weights_only=False)
    epoch = selected['epoch']
    score = winner['validation_macro_auroc']
    saved_config = selected['config']
    # Saved PTB-XL S4 checkpoints used a descriptive task name.
    task = saved_config['task']
    if task == 'PTB-XL all 71 labels':
        task = 'ptbxl_all'
    if (epoch != winner['epoch'] or selected.get('score', selected.get('best')) != score
            or task != config['task'] or saved_config['seed'] != config['seed']):
        raise ValueError('The selected checkpoint differs from the requested experiment or validation winner')
    checkpoint_digest = digest(path)
    write_json(run / 'final_evaluation_plan.json', {
        'selected_epoch': epoch, 'selection_basis': 'validation_only',
        'all_training_complete': True, 'validation_macro_auroc': score,
        'checkpoint_sha256': checkpoint_digest})
    seed_all(config['seed'])
    model = load_model(config, len(data.classes), run).to(device)
    model.load_state_dict(selected['model'], strict=True)
    result = predict(model, data, 'test', device, config, epoch)
    metrics, targets, probabilities, _ = result
    metrics['checkpoint_sha256'] = checkpoint_digest
    if config['bootstrap_iterations']:
        intervals, draws, indices = bootstrap(targets, probabilities, data.groups,
                                              iterations=config['bootstrap_iterations'])
        write_json(run / 'test_bootstrap.json', intervals)
        np.savez_compressed(run / 'test_bootstrap_draws.npz', per_class_auc=draws, row_draws=indices)
    store_predictions(run, 'test', data, epoch, result)
    write_json(run / 'status.json', {'state': 'complete', 'epoch': config['epochs'],
               'epochs': config['epochs'], 'best_epoch': epoch, 'best_macro_auroc': score,
               'test_macro_auroc': metrics['macro_auroc']})
    print(f'epoch {epoch} test AUROC {metrics["macro_auroc"]:.6f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'evaluate'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read_json(args.config)
    if config['model'] == 'net1d':
        torch.multiprocessing.set_sharing_strategy('file_system')
    data = InputData(config, backend=config['model'])
    device = torch.device('cuda')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.action == 'train':
        train(config, args.run_dir, data, device, args.resume)
    else:
        test(config, args.run_dir, data, device, args.checkpoint)


if __name__ == '__main__':
    main()
