"""Run the ECG-CAST paper workflows from the repository checkout."""
import argparse
from importlib import import_module
import subprocess
import sys

from .paths import ROOT


PREPARATION = {
    'mimic': ('data.mimic.prepare', ()),
    'challenge': ('data.benchmarks.challenge', ()),
    'cpsc-extra': ('data.benchmarks.cpsc_extra.prepare', ()),
    'chapman': ('data.benchmarks.chapman', ()),
    'sph': ('data.benchmarks.sph', ()),
    'zzu': ('data.benchmarks.zzu', ()),
    'ptbxl-native': ('data.benchmarks.ptbxl.native', ()),
    'ptbxl-250hz': ('data.benchmarks.ptbxl.pack_250hz', ()),
    'ptbxl-100hz': ('data.benchmarks.ptbxl.cache_100hz', ()),
    'ptbxl-hierarchy': ('data.benchmarks.ptbxl.hierarchy', ()),
    's4-inputs': ('data.benchmark_inputs', ()),
    'comparator': ('benchmarks.cli', ('prepare',)),
    'comparator-echonext': ('benchmarks.cli', ('prepare-echonext',)),
    'label-efficiency': ('efficiency.cli', ('prepare',)),
}
TRAINERS = {
    's4': 'training.cli',
    'comparator': 'benchmarks.cli',
    'label-efficiency': 'efficiency.cli',
}
ACTIONS = ('prepare', 'pretrain', 'train', 'evaluate', 'plan', 'results')


def dispatch(target, args):
    module, prefix = target
    return import_module(f'ecg_cast.{module}').main([*prefix, *args])


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='ecg-cast', description=__doc__)
    parser.add_argument('command', choices=ACTIONS)
    command = parser.parse_args(args[:1]).command
    remaining = args[1:]
    if command == 'results':
        return subprocess.run([sys.executable, str(ROOT / 'results/reproduce.py'), *remaining], check=False).returncode
    if command == 'pretrain':
        return dispatch(('training.cli', ('pretrain',)), remaining)
    if command == 'prepare':
        workflows = PREPARATION
    else:
        workflows = {name: (module, (command, 's4') if name == 's4' and command != 'plan'
                            else (command,)) for name, module in TRAINERS.items()}
        if command == 'plan':
            workflows.pop('comparator')
    selector = argparse.ArgumentParser(prog=f'ecg-cast {command}')
    selector.add_argument('workflow', choices=workflows)
    selected = selector.parse_args(remaining[:1]).workflow
    return dispatch(workflows[selected], remaining[1:])


if __name__ == '__main__':
    raise SystemExit(main())
