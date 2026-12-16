"""The released Net1D, loaded from its verified, unmodified source."""
import hashlib
import importlib.util
import json
import os
from functools import cache
from pathlib import Path

from ecg_cast.paths import ROOT


@cache
def source_provenance():
    manifest = json.loads((ROOT / 'configs/benchmarks/comparators/net1d_source.json').read_text())
    source_file = Path(os.environ['ECG_CAST_COMPARATOR_SOURCE']) / manifest['upstream_source']
    if hashlib.sha256(source_file.read_bytes()).hexdigest() != manifest['files_sha256']['ecg_founder.py']:
        raise RuntimeError('Net1D model source differs from the pinned Reality Check release')
    return manifest


@cache
def released_model():
    manifest = source_provenance()
    path = Path(os.environ['ECG_CAST_COMPARATOR_SOURCE']) / manifest['upstream_source']
    spec = importlib.util.spec_from_file_location('_released_net1d', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Net1D


def build_model(n_classes):
    if type(n_classes) is not int or n_classes < 1:
        raise ValueError('n_classes must be a positive integer')
    return released_model()(n_classes=n_classes, **source_provenance()['constructor'])
