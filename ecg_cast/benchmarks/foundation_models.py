"""Import only the three requested wrappers from the pinned benchmark source."""

import ast
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

COMMIT = '238409835ef55358a10bbc3459dfa9aaa91ad5e5'
MODEL_SPECS = {
    'ecg_cpc': {'name': 'CPCWrapper', 'model_hz': 240, 'window_seconds': 2.5, 'precision': '32-true'},
    'ecg_jepa': {'name': 'ECGJEPAWrapper', 'model_hz': 250, 'window_seconds': 10.0, 'precision': '16-mixed'},
    'ecg_founder': {'name': 'ECGFounderWrapper', 'model_hz': 500, 'window_seconds': 2.5, 'precision': '16-mixed'},
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_class(file, class_name, scope):
    source = file.read_text()
    tree = ast.parse(source, filename=str(file))
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == class_name)
    code = '\n' * (node.lineno - 1) + ast.get_source_segment(source, node) + '\n'
    exec(compile(code, str(file), 'exec'), scope)
    return scope[class_name]


def source_dir(config):
    source = Path(config['upstream_dir']).resolve()
    for relative, digest in config['upstream_source_sha256'].items():
        if sha(source / relative) != digest:
            raise ValueError(f'Pinned Reality Check source differs: {relative}')
    sys.path.insert(0, str(source))
    return source


def prepare_cpc_aux(config, run):
    """Bridge frozen PTB-XL target metadata to the stock CPC constructor."""
    import pandas as pd
    import yaml
    import pickle

    root = Path(config['cpc_metadata_source'])
    classes = json.loads((root / 'classes.json').read_text())
    targets = np.load(root / 'targets.npy', mmap_mode='r', allow_pickle=False)
    if len(classes) != 71 or targets.shape != (21799, 71):
        raise ValueError('Expected the frozen 71-label PTB-XL cohort for original CPC initialization')
    metadata = run / 'cpc-ptbxl-metadata'
    metadata.mkdir(parents=True, exist_ok=True)
    if not (metadata / 'df_memmap.pkl').is_file():
        rows = pd.DataFrame({'label_all_filtered_numeric': [np.flatnonzero(t).tolist() for t in targets]})
        rows.to_pickle(metadata / 'df_memmap.pkl')
        with (metadata / 'lbl_itos.pkl').open('wb') as stream:
            pickle.dump({'label_all': classes}, stream)
    author_yaml = Path(config['config_path'])
    if sha(author_yaml) != config['config_sha256']:
        raise ValueError('Original CPC config does not match its verified digest')
    cpc_cfg = yaml.safe_load(author_yaml.read_text())
    cpc_cfg['trainer']['pretrained'] = str(Path(config['checkpoint_path']).resolve())
    cpc_cfg['data0'] = {**cpc_cfg.get('data0', {}), 'path': str(metadata.resolve())}
    copied = run / 'cpc.resolved.yaml'
    copied.write_text(yaml.safe_dump(cpc_cfg, sort_keys=False))
    return str(copied.resolve())


def make_model(config, run, n_classes):
    if sha(config['checkpoint_path']) != config['checkpoint_sha256']:
        raise ValueError('Initial checkpoint does not match the publisher-identified digest')
    source = source_dir(config)
    from clinical_ts.utils.heads import LearnableQueryAttentionPoolingHead, LearnableQueryAttentionPoolingHeadConfig

    scope = dict(__name__=__name__, nn=nn, torch=torch, np=np, dataclass=dataclass, chain=chain,
                 LearnableQueryAttentionPoolingHead=LearnableQueryAttentionPoolingHead,
                 LearnableQueryAttentionPoolingHeadConfig=LearnableQueryAttentionPoolingHeadConfig)
    load_class(source / 'main_lite_base.py', 'FMWrapperBase', scope)
    model = config['model']
    spec = MODEL_SPECS[model]
    options = dict(num_classes=n_classes, num_output_tokens=int(spec['model_hz'] * spec['window_seconds']),
                   eval_mode='finetuning_linear', lr=0.001, discriminative_lr_factor=0.1)
    if model == 'ecg_cpc':
        from clinical_ts.models.ecg_foundation_models.ecg_cpc.basic_io import load_model_from_config
        scope['load_model_from_config'] = load_model_from_config
        options['config_path'] = prepare_cpc_aux(config, run)
    elif model == 'ecg_jepa':
        from clinical_ts.models.ecg_foundation_models.ecg_jepa.ecg_jepa_utils import load_encoder
        scope['load_encoder'] = load_encoder
        options['pretrained_path'] = config['checkpoint_path']
    else:
        from clinical_ts.models.ecg_foundation_models.ecg_founder import Net1D
        scope['Net1D'] = Net1D
        options['pretrained_path'] = config['checkpoint_path']
    cls = load_class(source / 'clinical_ts/models/fm_ecg.py', spec['name'], scope)
    return cls(**options)
