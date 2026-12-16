"""Reality Check linear-head fine-tuning using frozen native benchmark cohorts."""

import argparse
import json
from pathlib import Path
import time

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
import torch
from torch.nn import functional as F

from .data import InputData
from .metrics import aggregate_windows, bootstrap, recording_metrics
from .runtime import (evaluation_checkpoint, export_predictions, read_history, read_json,
                      save_history, validation_winner, write_json)
from .foundation_models import COMMIT, MODEL_SPECS, make_model, sha


RELEASED_LABEL_COUNTS = {'ptbxl_all': 71, 'ptbxl_sub': 23, 'ptbxl_super': 5,
                         'cpsc': 33, 'cpsc2018': 9, 'georgia': 50, 'chapman': 42, 'ningbo': 68,
                         'sph': 35, 'echonext': 11, 'zzupecg': 58}


ECHONEXT_SCALING_LABELS = ['lvef_lte_45_flag', 'lvwt_gte_13_flag', 'tricuspid_regurgitation_moderate_or_greater_flag', 'rv_systolic_dysfunction_moderate_or_greater_flag', 'pasp_gte_45_flag', 'tr_max_gte_32_flag']


def validate_config(cfg):
    if cfg['model'] not in MODEL_SPECS or cfg['task'] not in RELEASED_LABEL_COUNTS:
        raise ValueError('Unknown model or frozen benchmark')
    expected = MODEL_SPECS[cfg['model']]
    result = {'seed': 42, 'epochs': 100, 'bootstrap_iterations': 1000, **cfg}
    for key in ('source_hz', 'epochs', 'seed', 'bootstrap_iterations'):
        if type(result[key]) is not int or result[key] < 0:
            raise ValueError(f'Expected nonnegative integer for {key}')
    if not result['source_hz'] or not result['epochs']:
        raise ValueError('Source rate and epochs must be positive')
    return {**result, **expected}


def aggregate(data, split, batches):
    if not batches:
        raise RuntimeError(f'No evaluation batches for {split}')
    logits, labels, ids, starts = (torch.cat(items) for items in zip(*batches))
    # The original Lightning runner moves FP32 logits to CPU before sigmoid.
    probs = logits.float().sigmoid().numpy()
    return aggregate_windows(data, split, probs, labels.numpy(), ids.numpy(), starts.numpy())[:2]


def score(data, split, batches):
    targets, probabilities = aggregate(data, split, batches)
    metrics = recording_metrics(data, targets, probabilities)
    metrics['eligible_cohort'] = data.cohort[split]
    return metrics, targets, probabilities


class Checkpoint(ModelCheckpoint):
    FILE_EXTENSION = '.pt'


class FineTune(pl.LightningModule):
    def __init__(self, model, data, run, config):
        super().__init__()
        self.model = model
        self.data = data
        self.run = run
        self.config = config
        self.validation_batches = []
        self.test_batches = []
        self.test_result = None
        self.tick = time.monotonic()

    def configure_optimizers(self):
        from clinical_ts.utils.schedulers import get_constant_schedule

        optimizer = torch.optim.AdamW(self.model.get_params(), lr=0.001, weight_decay=0.001)
        return [optimizer], [{'scheduler': get_constant_schedule(optimizer), 'interval': 'step', 'frequency': 1}]

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, index):
        x, y, _, _ = batch
        loss = F.binary_cross_entropy_with_logits(self(x), y.float())
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite fine-tuning BCE')
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=len(y))
        if index == 0 or (index + 1) % 100 == 0:
            write_json(self.run / 'status.json', {'state': 'training', 'epoch': self.current_epoch,
                        'current_epoch': self.current_epoch + 1, 'batch': index + 1,
                        'steps': int(self.trainer.num_training_batches), 'epochs': self.config['epochs']})
        return loss

    def collect(self, batch):
        x, y, row, start = batch
        return self(x).detach().cpu(), y.cpu(), row.cpu(), start.cpu()

    def validation_step(self, batch, index):
        self.validation_batches.append(self.collect(batch))

    def on_validation_epoch_end(self):
        metrics, _, _ = score(self.data, 'validation', self.validation_batches)
        self.validation_batches.clear()
        # Lightning logs the numeric callback metric at its default floating precision.
        monitor_score = float(torch.tensor(metrics['macro_auroc'], dtype=torch.float32))
        self.log('macro_auc_agg_val0', monitor_score, prog_bar=False, logger=True)
        self.log('macro_ap_agg_val0', metrics['macro_auprc'], logger=True)
        epoch = self.current_epoch + 1
        write_json(self.run / 'epochs' / f'{epoch:03d}' / 'validation_metrics.json', metrics)
        row = {'epoch': epoch, 'validation_macro_auroc': metrics['macro_auroc'], 'monitored_macro_auroc': monitor_score,
               'validation_macro_auprc': metrics['macro_auprc'], 'validation_bce': metrics['recording_bce'],
               'step': int(self.global_step), 'seconds': time.monotonic() - self.tick}
        self.tick = time.monotonic()
        # A resume after interruption can re-run uncommitted validation. Replace its row.
        path = self.run / 'history.jsonl'
        history = read_history(self.run) if path.is_file() else []
        history = [previous for previous in history if previous['epoch'] < epoch] + [row]
        save_history(self.run, history)
        print(json.dumps(row), flush=True)

    def test_step(self, batch, index):
        self.test_batches.append(self.collect(batch))

    def on_test_epoch_end(self):
        self.test_result = score(self.data, 'test', self.test_batches)
        self.test_batches.clear()


def data_and_model(config, run):
    if sha(config['input_receipt']) != config['input_receipt_sha256']:
        raise ValueError('Frozen input receipt differs from the staged configuration')
    data = InputData(config)
    expected = RELEASED_LABEL_COUNTS[config['task']]
    scaling_labels = config.get('echonext_scaling_labels')
    if scaling_labels is not None:
        if config['task'] != 'echonext' or scaling_labels != ECHONEXT_SCALING_LABELS:
            raise ValueError('Invalid task or ordered targets for EchoNext scaling')
        if data.classes != scaling_labels:
            raise ValueError('Prepared outputs differ from the six frozen EchoNext targets')
        expected = len(scaling_labels)
    found = len(data.classes)
    if expected != found:
        raise ValueError(f'Unexpected target count: pinned launcher has {expected}, prepared data have {found}')
    pl.seed_everything(config['seed'], workers=False)
    model = make_model(config, run, found)
    groups = model.get_params()
    names = {id(p): name for name, p in model.named_parameters()}
    membership = [p for group in groups for p in group['params']]
    if len({id(p) for p in membership}) != len(membership):
        raise ValueError('Repeated tensor in released parameter groups')
    if [group['lr'] for group in groups] != [0.001, 0.001 * 0.1, 0.001 * 0.1 * 0.1]:
        raise ValueError('Unexpected released discriminative fine-tuning schedule')
    semantics = {key: config[key] for key in ('model','model_hz','window_seconds','precision','task')}
    semantics.update(upstream_commit=COMMIT, eligible_cohort=data.cohort, vocabulary=data.classes,
                     launcher_output_dimension=expected, model_output_dimension=found,
                     optimizer_groups=[{'lr': group['lr'], 'parameters': [names[id(p)] for p in group['params']],
                                        'parameter_elements': sum(p.numel() for p in group['params'])} for group in groups],
                     cuda=torch.version.cuda, torch=torch.__version__, pytorch_lightning=pl.__version__,
                     downstream_batch_size=64, weight_decay=0.001, scheduler='constant',
                     val_and_test='mean of complete nonoverlapping window sigmoid probabilities')
    write_json(run / 'model_protocol.json', semantics)
    return FineTune(model, data, run, config)


def trainer(args, config, checkpoint=None):
    callbacks = [checkpoint] if checkpoint is not None else []
    logger = TensorBoardLogger(save_dir=str(args.run_dir), name='tensorboard', version='')
    return pl.Trainer(accelerator='gpu', devices=1, precision=config['precision'],
                      max_epochs=config['epochs'], min_epochs=config['epochs'], num_sanity_val_steps=0,
                      accumulate_grad_batches=1, default_root_dir=args.run_dir, benchmark=True,
                      callbacks=callbacks, logger=logger, enable_progress_bar=False,
                      enable_checkpointing=checkpoint is not None, enable_model_summary=False,
                      log_every_n_steps=25)


def train(args, config, module):
    root = args.run_dir
    last = root / 'last.pt'
    if args.resume != last.is_file():
        raise ValueError('Expected --resume exactly when a retained last.pt exists')
    checkpoint = Checkpoint(dirpath=root, filename='best', monitor='macro_auc_agg_val0', mode='max',
                            save_top_k=1, save_last=True, save_on_train_epoch_end=False,
                            enable_version_counter=False)
    runner = trainer(args, config, checkpoint)
    runner.fit(module, train_dataloaders=module.data.loader('train'),
               val_dataloaders=module.data.loader('validation'), ckpt_path=str(last) if args.resume else None)
    winner = validation_winner(read_history(root), config['epochs'], 'monitored_macro_auroc')
    write_json(root / 'status.json', {'state': 'training_complete', 'epoch': config['epochs'],
                                      'best_epoch': winner['epoch'],
                                      'best_macro_auroc': winner['validation_macro_auroc']})


def test(args, config, module):
    root = args.run_dir
    status_path = root / 'status.json'
    path, winner = evaluation_checkpoint(root, args.checkpoint, config['epochs'], 'monitored_macro_auroc')
    source_config = read_json(path.parent / 'resolved_config.json')
    keys = ('model', 'task', 'seed', 'echonext_scaling_labels')
    if any(source_config.get(key) != config.get(key) for key in keys):
        raise ValueError('The selected checkpoint belongs to a different experiment')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    epoch = int(saved['epoch']) + 1
    if epoch != winner['epoch']:
        raise RuntimeError('Checkpoint epoch differs from the validation-only selection')
    status = {'epoch': config['epochs'], 'best_epoch': epoch,
              'best_macro_auroc': winner['validation_macro_auroc']}
    module.load_state_dict(saved['state_dict'], strict=True)
    write_json(status_path, {**status, 'state': 'evaluating_test'})
    runner = trainer(args, config)
    runner.test(module, dataloaders=module.data.loader('test'), verbose=False)
    metrics, targets, probabilities = module.test_result
    metrics.update(selected_epoch=epoch, checkpoint_sha256=sha(path))
    if config['bootstrap_iterations']:
        intervals, _, _ = bootstrap(targets, probabilities, module.data.groups,
                                     iterations=config['bootstrap_iterations'])
        metrics['recording_bootstrap'] = intervals
    write_json(root / 'test_metrics.json', metrics)
    export_predictions(root, 'test', module.data, epoch, targets, probabilities)
    write_json(status_path, {**status, 'state': 'complete', 'test_macro_auroc': metrics['macro_auroc']})
    print(json.dumps({'selected_epoch': epoch, 'macro_auroc': metrics['macro_auroc'],
                      'macro_auprc': metrics['macro_auprc']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train','evaluate','inspect'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    config = validate_config(json.loads(args.config.read_text()))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_record = args.run_dir / 'resolved_config.json'
    if config_record.is_file():
        if json.loads(config_record.read_text()) != config:
            raise ValueError('Frozen run configuration differs')
    else:
        write_json(config_record, config)
    module = data_and_model(config, args.run_dir)
    if args.action == 'train':
        train(args, config, module)
    elif args.action == 'evaluate':
        test(args, config, module)
    else:
        data = module.data
        print(json.dumps({'model': config['model'], 'task': config['task'],
                          'labels': len(data.classes), 'cohort': data.cohort,
                          'model_parameters': sum(p.numel() for p in module.model.parameters())}, indent=2), flush=True)


if __name__ == '__main__':
    main()
