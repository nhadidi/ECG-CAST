"""Load the verified MIMIC S4 backbone and keep a fresh target head."""
from pathlib import Path

import torch

from .common import sha

HEAD_KEYS = {'decoder.weight', 'decoder.bias'}


def load_backbone(model, source_config, *, downstream_outputs):
    path = Path(source_config['path'])
    if sha(path) != source_config['sha256']:
        raise ValueError('MIMIC checkpoint digest does not match the transfer receipt')
    weights = torch.load(path, map_location='cpu', weights_only=True)
    source_classes = source_config['source_label_count']
    current = model.state_dict()
    if set(weights) != set(current):
        raise ValueError('MIMIC and target model state names differ')
    width = model.decoder.in_features
    if (weights['decoder.weight'].shape != (source_classes, width) or weights['decoder.bias'].shape != (source_classes,)
            or model.decoder.out_features not in downstream_outputs):
        raise ValueError('Unexpected source or downstream head shape')
    fresh_head = {name: current[name].detach().clone() for name in HEAD_KEYS}
    backbone = {name: value for name, value in weights.items() if name not in HEAD_KEYS}
    model.load_state_dict({**backbone, **fresh_head}, strict=True)
    for name, value in model.state_dict().items():
        expected = fresh_head[name] if name in HEAD_KEYS else backbone[name]
        if not torch.equal(value.detach().cpu(), expected.cpu()):
            raise RuntimeError(f'Unexpected initial weights for {name}')
    return {'source_epoch': source_config['epoch'], 'source_checkpoint_sha256': source_config['sha256'],
            'source_label_count': source_classes,
            'copied_backbone_tensors': len(backbone), 'fresh_head_tensors': sorted(HEAD_KEYS)}
