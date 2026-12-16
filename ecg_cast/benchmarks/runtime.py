"""Run artifacts and validation-only checkpoint selection shared by comparators."""

import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_history(run):
    return [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines()]


def save_history(run, history):
    path = run / 'history.jsonl'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in history))
    temporary.replace(path)


def validation_winner(history, epochs, key='validation_macro_auroc'):
    if [entry['epoch'] for entry in history] != list(range(1, epochs + 1)):
        raise RuntimeError('Expected a complete validation history at the configured epoch budget')
    return max(history, key=lambda row: row[key])


def evaluation_checkpoint(run, path, epochs, key='validation_macro_auroc'):
    """Find the selected epoch in the existing run without modifying its artifacts."""
    checkpoint = path or run / 'best.pt'
    source = checkpoint.parent
    status = read_json(source / 'status.json')
    if status['state'] not in ('training_complete', 'complete', 'evaluating_test') or status['epoch'] != epochs:
        raise RuntimeError('Expected a completed training run alongside the selected checkpoint')
    winner = validation_winner(read_history(source), epochs, key)
    if winner['epoch'] != status['best_epoch']:
        raise RuntimeError('Saved best epoch differs from the validation history')
    if not (source / 'best.pt').samefile(checkpoint):
        raise RuntimeError('Expected the validation-selected best.pt from the source run')
    for name in ('final_evaluation_plan.json', 'test_metrics.json'):
        receipt = source / name
        if receipt.is_file():
            expected = read_json(receipt).get('checkpoint_sha256')
            if expected is not None and expected != digest(checkpoint):
                raise RuntimeError(f'Checkpoint digest differs from the {name} receipt')
    return checkpoint, winner


def export_predictions(run, split, data, epoch, targets, probabilities, **extra):
    rows = data.rows[split]
    identifiers = {}
    if data.records is not None:
        for name in ('record_id', 'ecg_id', 'patient_id', 'patient_key'):
            if name in data.records:
                identifiers[name] = data.records.iloc[rows][name].to_numpy(dtype=str)
    np.savez_compressed(run / f'{split}_predictions.npz', probabilities=probabilities,
                        targets=targets, row_indices=rows, **extra, **identifiers,
                        classes=np.asarray(data.classes), selected_epoch=np.array(epoch))
