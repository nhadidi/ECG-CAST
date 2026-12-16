#!/usr/bin/env python3
"""Rebuild the ECG-CAST paper tables and EchoNext scaling figure."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ARMS = {
    'net1d': 'Net1D',
    's4_100': 'S4 100 Hz',
    's4_250': 'S4 250 Hz',
    's4_250_rdrop': 'S4 250 Hz + R-Drop',
    'ecg_cpc': 'ECG-CPC',
    'ecg_jepa': 'ECG-JEPA',
    'ecg_founder': 'ECGFounder',
    'ecg_cast': 'ECG-CAST',
}
TASKS = (
    'Ningbo', 'CPSC 2018', 'CPSC-Extra', 'Georgia', 'Chapman', 'SPH',
    'PTB-XL (all)', 'ZZU pECG', 'EchoNext', 'PTB-XL (subclasses)', 'PTB-XL (superclasses)',
)
OUTCOMES = {
    'lvef_lte_45_flag': 'LVEF',
    'lvwt_gte_13_flag': 'LV thickness',
    'tricuspid_regurgitation_moderate_or_greater_flag': 'TR severity',
    'rv_systolic_dysfunction_moderate_or_greater_flag': 'RV function',
    'pasp_gte_45_flag': 'PASP',
    'tr_max_gte_32_flag': 'TR velocity',
}
SCALING_STYLES = {
    's4_mimic_e20': ('ECG-CAST', '#1555a0', 'o', '-'),
    's4_scratch': ('S4 from scratch', '#56606b', 's', '--'),
    'ecg_cpc': ('ECG-CPC', '#008273', '^', '-'),
    'ecg_jepa': ('ECG-JEPA', '#b75410', 'D', '-'),
    'ecg_founder': ('ECGFounder', '#8256a0', 'v', '-'),
}
TRAIN_SIZES = (204, 410, 819, 1639, 3277, 6554, 13110, 26218)
PAPER_SEEDS = (42, 43, 44)


def read_csv(name):
    with (DATA / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, header, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def write_tex(path, align, header, rows, group_header=None, separate_last=False):
    end_row = ' ' + chr(92) * 2
    text = [r'\begin{tabular}{' + align + '}', r'\hline']
    if group_header:
        text.append(group_header + end_row)
    text.extend([' & '.join(header) + end_row, r'\hline'])
    for index, row in enumerate(rows):
        if separate_last and index == len(rows) - 1:
            text.append(r'\hline')
        text.append(' & '.join(row) + end_row)
    text.extend([r'\hline', r'\end{tabular}'])
    path.write_text('\n'.join(text) + '\n')


def table_ii_marks(scores, by_seed):
    leaders = {task: max(arms, key=arms.get) for task, arms in scores.items()}
    marks = {}
    for row in read_csv('table-ii-bootstrap.csv'):
        task, model = row['task'], row['model']
        reference = leaders[task]
        values = scores[task]
        low, high = float(row['ci95_low']), float(row['ci95_high'])
        seed_scores = json.loads(row['seed_macro_aurocs'])
        if ((task, model) in marks or row['reference_model'] != reference
                or not (math.isfinite(low) and math.isfinite(high) and low <= high)
                or set(seed_scores) != {str(seed) for seed in PAPER_SEEDS}
                or any(not math.isclose(seed_scores[str(seed)], by_seed[seed][task][model],
                                        rel_tol=0, abs_tol=1e-12)
                       for seed in PAPER_SEEDS)
                or not math.isclose(float(row['macro_auroc']), values[model], rel_tol=0, abs_tol=1e-12)
                or not math.isclose(float(row['reference_minus_model']), values[reference] - values[model],
                                    rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f'Table II bootstrap results differ from the three-seed scores for {task}, {model}')
        style = 'bold_underline' if model == reference else 'bold' if low <= 0 <= high else 'plain'
        if row['style'] != style or (model == reference and (low, high) != (0, 0)):
            raise ValueError(f'Invalid bootstrap marking for {task}, {model}')
        marks[task, model] = style
    if set(marks) != {(task, model) for task in TASKS for model in ARMS}:
        raise ValueError('Table II bootstrap results must cover every task and model')
    return marks


def build_tables(output, seeds):
    cohorts = read_csv('downstream-cohorts.csv')
    expected = ('PTB-XL' if task == 'PTB-XL (all)' else task for task in TASKS[:9])
    if [row['dataset'] for row in cohorts] != list(expected):
        raise ValueError('Table I requires the nine datasets in paper order')
    header = ['Dataset', 'Targets', 'Train', 'Validation', 'Test']
    rows = [[r['dataset'], r['targets'], *(f'{int(r[key]):,}' for key in ('train', 'validation', 'test'))]
            for r in cohorts]
    write_csv(output / 'table-I.csv', header, rows)
    write_tex(output / 'table-I.tex', 'lrrrr', header, rows)

    raw = read_csv('downstream-auroc.csv')
    by_seed = {}
    for seed in seeds:
        subset = [row for row in raw if int(row['seed']) == seed]
        if [row['task'] for row in subset] != list(TASKS):
            raise ValueError(f'Table II requires all 11 tasks in paper order for seed {seed}')
        by_seed[seed] = {row['task']: {key: float(row[key]) for key in ARMS} for row in subset}
        if not all(0 <= value <= 1 for row in by_seed[seed].values() for value in row.values()):
            raise ValueError(f'Table II contains an invalid AUROC for seed {seed}')
    scores = {
        task: {key: fmean(by_seed[seed][task][key] for seed in seeds) for key in ARMS}
        for task in TASKS
    }
    marks = table_ii_marks(scores, by_seed) if tuple(sorted(seeds)) == PAPER_SEEDS else {}
    scores['Mean (9 datasets)'] = {key: fmean(scores[task][key] for task in TASKS[:9]) for key in ARMS}
    header = ['Task', *ARMS.values(), 'Gain']
    rows, tex_rows = [], []
    decimals = 3 if marks else 4
    for task, values in scores.items():
        gain = f"{values['ecg_cast'] - values['s4_250_rdrop']:+.4f}"
        formatted = [f'{value:.{decimals}f}' for value in values.values()]
        marked = []
        highest = max(values.values())
        for model, value in zip(values, formatted):
            if marks:
                style = marks.get((task, model), 'plain')
            else:
                style = 'bold' if values[model] == highest else 'plain'
            if style in ('bold', 'bold_underline'):
                value = r'\textbf{' + value + '}'
            if style == 'bold_underline':
                value = r'\underline{' + value + '}'
            marked.append(value)
        rows.append([task, *formatted, gain])
        tex_rows.append([task, *marked, gain])
    write_csv(output / 'table-II.csv', header, rows)
    write_tex(output / 'table-II.tex', 'lrrrrrrrrr', header, tex_rows,
              group_header=r' & \multicolumn{4}{c}{Trained from scratch} & '
                           r'\multicolumn{4}{c}{Pretrained and fine-tuned} & ',
              separate_last=True)


    published = read_csv('published-comparators.csv')
    if [row['task'] for row in published] != list(TASKS[:9]):
        raise ValueError('Published comparison requires the same nine datasets')
    comparison = []
    for key in ('ecg_cpc', 'ecg_jepa', 'ecg_founder'):
        paper_mean = fmean(float(row[key]) for row in published)
        rerun_mean = scores['Mean (9 datasets)'][key]
        comparison.append([ARMS[key], paper_mean, rerun_mean, rerun_mean - paper_mean])
    write_csv(output / 'published-comparator-means.csv',
              ['Model', 'Published mean AUROC', 'Rerun mean AUROC', 'Rerun minus published'], comparison)


def scaling_inputs(seed):
    points = {model: {} for model in SCALING_STYLES}
    epochs, sample_counts = {}, {}
    for row in read_csv('echonext-scaling.csv'):
        if int(row['seed']) != seed:
            continue
        model, subset = row['model'], row['subset']
        samples = int(row['train_records'])
        if (row['state'], int(row['test_records'])) != ('complete', 5442):
            raise ValueError(f'Unexpected scaling run for {model}/{subset}')
        if samples in points[model] or (model, subset) in epochs:
            raise ValueError(f'Duplicate scaling run for {model}/{subset}')
        auc = float(row['test_macro_auroc'])
        if not 0 <= auc <= 1:
            raise ValueError(f'Invalid macro AUROC for {model}/{subset}')
        points[model][samples] = auc
        epochs[model, subset] = row['selected_epoch']
        if sample_counts.setdefault(subset, samples) != samples:
            raise ValueError(f'Mismatched training size across arms at {subset}')
    if any(sorted(arm) != list(TRAIN_SIZES) for arm in points.values()):
        raise ValueError(f'Seed {seed} requires all eight sizes in each of five arms')

    labels = {}
    for row in read_csv('echonext-per-label.csv'):
        if int(row['seed']) != seed:
            continue
        model, subset, outcome = row['model'], row['subset'], row['target']
        key = model, sample_counts[subset], outcome
        if row['selected_epoch'] != epochs[model, subset] or outcome not in OUTCOMES or key in labels:
            raise ValueError(f'Unmatched per-label score for {model}/{subset}/{outcome}')
        labels[key] = float(row['test_auroc'])
    for model, scores in points.items():
        for samples, macro_auc in scores.items():
            average = fmean(labels[model, samples, outcome] for outcome in OUTCOMES)
            if not math.isclose(average, macro_auc, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f'Macro AUROC differs from the six-label mean for {model}/{samples}')

    gains = [[100 * (labels['s4_mimic_e20', samples, outcome] - labels['s4_scratch', samples, outcome])
              for samples in TRAIN_SIZES] for outcome in OUTCOMES]
    gains.append([fmean(column) for column in zip(*gains)])
    return points, gains


def mean_scaling_inputs(seeds):
    by_seed = [scaling_inputs(seed) for seed in seeds]
    points = {
        model: {size: fmean(scores[model][size] for scores, _ in by_seed) for size in TRAIN_SIZES}
        for model in SCALING_STYLES
    }
    gains = [
        [fmean(cell) for cell in zip(*rows)]
        for rows in zip(*(gain for _, gain in by_seed))
    ]
    return points, gains


def render_figure(output, points, gains, seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
    import numpy as np
    from scipy.optimize import least_squares

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8,
        'axes.edgecolor': '#86939e',
        'axes.linewidth': 0.65,
        'pdf.fonttype': 42,
        'xtick.color': '#263444',
        'ytick.color': '#263444',
        'axes.labelcolor': '#263444',
    })
    fig = plt.figure(figsize=(7.2, 2.85), facecolor='white')
    left = fig.add_axes((0.080, 0.235, 0.408, 0.615))
    right = fig.add_axes((0.635, 0.235, 0.351, 0.615))
    curve_label = 'Lower is better' if seeds == [42] else f'Seed {seeds[0]} · Lower is better'
    gain_label = 'ECG-CAST − S4 from scratch, in AUROC points'
    if len(seeds) > 1:
        curve_label = f'Mean of {len(seeds)} seeds · Lower is better'
        gain_label = 'ECG-CAST − scratch S4, mean AUROC points'
    for x, title, subtitle in [
        (0.015, 'A  Transfer across training sizes', curve_label),
        (0.536, 'B  Pretraining gain by outcome', gain_label),
    ]:
        fig.text(x, 0.975, title, fontsize=9.3, color='#182635', fontweight='bold', va='top')
        fig.text(x, 0.901, subtitle, fontsize=7.4, color='#415167', va='top')

    samples = np.asarray(TRAIN_SIZES, dtype=float)
    dense = np.geomspace(samples[0], samples[-1], 250)

    def curve(params, counts):
        amplitude, exponent, floor = params
        return amplitude * (counts / samples[0]) ** (-exponent) + floor

    for model, (name, color, marker, line) in SCALING_STYLES.items():
        errors = 1 - np.array([points[model][size] for size in TRAIN_SIZES])
        fit = least_squares(lambda params: curve(params, samples) - errors,
                            x0=[0.2, 0.25, 0.1], bounds=(0, np.inf))
        if not fit.success:
            raise RuntimeError(f'Power-law fit failed for {name}')
        left.plot(dense, curve(fit.x, dense), ls=line, color=color, lw=1.1)
        left.plot(samples, errors, ls='none', marker=marker, color=color,
                  mfc='white', mew=1, ms=3.5, label=name, zorder=3)
    ticks = [0.16, 0.18, 0.20, 0.23, 0.26, 0.30]
    left.set(xscale='log', yscale='log', xlim=(175, 31100), ylim=(0.150, 0.326),
             ylabel='1 − test macro AUROC', xlabel='Labeled training ECGs')
    left.xaxis.set_major_locator(FixedLocator(samples))
    left.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    left.yaxis.set_major_locator(FixedLocator(ticks))
    left.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
    left.legend(loc='upper right', frameon=True, edgecolor='#e0e7eb',
                fontsize=6.4, borderpad=0.4, labelspacing=0.25)
    left.grid(which='major', color='#dce3e9', lw=0.55)
    left.set_axisbelow(True)

    color = LinearSegmentedColormap.from_list('gain', ['#efb07d', '#f3f6fb', '#15599a'])
    values = np.asarray(gains)
    norm = TwoSlopeNorm(vmin=min(-0.45, values.min()), vcenter=0, vmax=max(11.6, values.max()))
    right.imshow(values, cmap=color, norm=norm,
                 interpolation='none', aspect='auto')
    right.set(xticks=range(len(samples)), xticklabels=[f'{int(n):,}' for n in samples],
              yticks=range(len(gains)), yticklabels=[*OUTCOMES.values(), 'Mean'],
              xlabel='Labeled training ECGs')
    right.set_xticks(np.arange(len(samples) + 1) - 0.5, minor=True)
    right.set_yticks(np.arange(len(gains) + 1) - 0.5, minor=True)
    right.grid(which='minor', color='white', linewidth=0.55)
    right.axhline(len(gains) - 1.5, color='#56738a', lw=0.75)
    for (row, column), value in np.ndenumerate(values):
        label = f'{value:.2f}'.replace('-', '−')
        right.text(column, row, label, ha='center', va='center',
                   fontsize=6.7, color='white' if value >= 5.8 else '#182635')
    right.tick_params(axis='y', which='both', length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    for ax in (left, right):
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='minor', length=0)
        ax.tick_params(axis='x', labelsize=6.7)
        ax.tick_params(axis='y', labelsize=7.0)
        plt.setp(ax.get_xticklabels(), rotation=28, ha='right', rotation_mode='anchor')
    fig.savefig(output / 'figure-1.pdf', metadata={'Title': 'ECG-CAST EchoNext label efficiency'})
    fig.savefig(output / 'figure-1.png', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'build')
    parser.add_argument('--tables-only', action='store_true')
    parser.add_argument('--benchmark-seeds', type=int, nargs='+', default=list(PAPER_SEEDS),
                        help='training seeds for Table II (default: 42 43 44)')
    parser.add_argument('--scaling-seeds', type=int, nargs='+', default=list(PAPER_SEEDS),
                        help='training seeds for Figure 1 (default: 42 43 44)')
    args = parser.parse_args()
    if len(set(args.benchmark_seeds)) != len(args.benchmark_seeds):
        parser.error('--benchmark-seeds must be distinct')
    if len(set(args.scaling_seeds)) != len(args.scaling_seeds):
        parser.error('--scaling-seeds must be distinct')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    build_tables(output, args.benchmark_seeds)
    if not args.tables_only:
        points, gains = mean_scaling_inputs(args.scaling_seeds)
        header = ['Outcome', *TRAIN_SIZES]
        rows = [[name, *(f'{value:.2f}' for value in row)]
                for name, row in zip([*OUTCOMES.values(), 'Mean'], gains)]
        write_csv(output / 'figure-1b-gains.csv', header, rows)
        render_figure(output, points, gains, args.scaling_seeds)
    print(f'Wrote the revised paper artifacts to {output}')


if __name__ == '__main__':
    main()
