"""Macro AUROC with the released undefined-class convention; AP is auxiliary."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def evaluate(y, p, classes, groups):
    y = np.asarray(y); p = np.asarray(p)
    if y.shape != p.shape or y.ndim != 2 or not np.isfinite(p).all():
        raise ValueError('Finite, equally shaped label and probability matrices required')
    rows = []
    for j, name in enumerate(classes):
        positives = int(y[:, j].sum()); defined = 0 < positives < len(y)
        rows.append(dict(label=name, positives=positives, negatives=len(y)-positives,
                         auroc=float(roc_auc_score(y[:, j], p[:, j])) if defined else .5,
                         auroc_defined=defined,
                         average_precision=float(average_precision_score(y[:, j], p[:, j])) if positives else 0.))
    group_metrics = {name: dict(labels=len(ids), auroc=float(np.mean([rows[j]['auroc'] for j in ids])),
                               average_precision=float(np.mean([rows[j]['average_precision'] for j in ids])))
                     for name, ids in groups.items()}
    clipped = np.clip(p.astype(np.float64), 1e-7, 1-1e-7)
    bce = -np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
    return dict(macro_auroc=group_metrics['all']['auroc'],
                macro_average_precision=group_metrics['all']['average_precision'],
                recording_bce=float(bce), groups=group_metrics, per_class=rows)


def weighted_bootstrap_auc(y, p, counts):
    """AUC of each resampled cohort, with exact score ties and no re-sorting.

    counts[draw, record] gives bootstrap multiplicities. Undefined AUCs are
    replaced by 0.5 for the macro average, as in the released evaluator.
    """
    y, p, counts = np.asarray(y), np.asarray(p), np.asarray(counts)
    if y.shape != p.shape or counts.ndim != 2 or counts.shape[1] != len(y):
        raise ValueError('Incompatible bootstrap shapes')
    result = np.full((len(counts), y.shape[1]), .5, dtype=np.float64)
    for j in range(y.shape[1]):
        order = np.argsort(p[:, j], kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(p[order, j])) + 1]
        weights = counts[:, order].astype(np.float64)
        positive = np.add.reduceat(weights * y[order, j], starts, axis=1)
        negative = np.add.reduceat(weights * (1-y[order, j]), starts, axis=1)
        total_positive = positive.sum(axis=1); total_negative = negative.sum(axis=1)
        numerator = (positive * (negative.cumsum(axis=1) - .5*negative)).sum(axis=1)
        np.divide(numerator, total_positive*total_negative, out=result[:, j],
                  where=(total_positive > 0) & (total_negative > 0))
    return result


def bootstrap(y, p, groups, iterations=1000, seed=20261111):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(y), size=(iterations, len(y)))
    counts = np.stack([np.bincount(row, minlength=len(y)) for row in ids])
    draws = weighted_bootstrap_auc(y, p, counts)
    # The released helper casts bootstrap results to float32 before percentiles.
    intervals = {name: np.percentile(draws[:, indices].mean(axis=1).astype(np.float32),
                                     [2.5, 97.5]).tolist() for name, indices in groups.items()}
    return dict(iterations=iterations, seed=seed, resampling_unit='recording',
                alpha=.95, undefined_class_auc=.5, intervals=intervals), draws, ids


def aggregate_windows(data, split, probabilities, labels, rows, starts, *, batched_mean=False):
    """Verify complete ordered windows and average their probabilities by ECG."""
    ordered = data.rows[split]
    counts = data.lengths[ordered] // data.native_window
    offsets = np.r_[0, counts.cumsum()]
    expected_starts = (np.arange(len(rows)) - np.repeat(offsets[:-1], counts)) * data.native_window
    if not np.array_equal(rows, np.repeat(ordered, counts)) or not np.array_equal(starts, expected_starts):
        raise ValueError(f'{split} rows or crop positions differ from the complete prepared windows')
    targets = np.asarray(data.targets[ordered], dtype=np.float32)
    if not np.array_equal(labels, np.repeat(targets, counts, axis=0)):
        raise ValueError(f'{split} crop targets differ from the prepared target matrix')
    if not np.isfinite(probabilities).all():
        raise ValueError(f'Nonfinite model probabilities for {split}')
    if batched_mean and np.all(counts == counts[0]):
        average = probabilities.reshape(len(counts), int(counts[0]), -1).mean(axis=1, dtype=np.float32)
    else:
        average = np.stack([probabilities[start:stop].mean(axis=0) for start, stop in zip(offsets[:-1], offsets[1:])])
    return targets, average, offsets


def recording_metrics(data, targets, probabilities):
    metrics = evaluate(targets, probabilities, data.classes, data.groups)
    per_label = [{**row, 'auprc': row['average_precision']} for row in metrics['per_class']]
    metrics.update(records=len(targets), labels_total=len(data.classes),
                   macro_auprc=metrics['macro_average_precision'], per_label=per_label,
                   labels_with_defined_auroc=sum(row['auroc_defined'] for row in per_label),
                   selection_uses_test=False)
    return metrics
