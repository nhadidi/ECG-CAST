"""Deterministic multilabel stratification for recording and patient cohorts.

The label counts and remaining quotas implement the Reality Check split rule.
Ties and repeated label decrements retain its ordering and RNG sequence.
Reference: AI4HealthUOL/ecg-fm-benchmarking@238409835ef55358a10bbc3459dfa9aaa91ad5e5
(code/clinical_ts/utils/stratify.py).
"""
import numpy as np


def stratify(data, classes, ratios, samples_per_group=None, *, random_seed=0):
    """Return ordered group positions for each fold, preserving duplicate labels."""
    samples_per_group = (np.ones(len(data), dtype=np.int64) if samples_per_group is None
                         else np.asarray(samples_per_group))
    class_index = {label: index for index, label in enumerate(classes)}
    counts = np.zeros((len(data), len(classes)), dtype=np.int64)
    for patient, labels in enumerate(data):
        np.add.at(counts[patient], [class_index[label] for label in labels], 1)

    active_counts = counts.sum(axis=0)
    patients_by_label = [np.flatnonzero(column) for column in counts.T]
    ratios = np.asarray(ratios, dtype=np.float64)
    label_quotas = active_counts[:, None] * ratios[None, :]
    sample_quotas = samples_per_group.sum() * ratios
    assignment = np.full(len(data), -1, dtype=np.int64)
    remaining_samples = samples_per_group.sum()
    rng = np.random.RandomState(random_seed)

    for _ in classes:
        active_labels = np.flatnonzero(active_counts)
        if remaining_samples == 0 or not len(active_labels):
            break
        label = active_labels[np.argmin(active_counts[active_labels])]
        candidates = patients_by_label[label]
        candidates = candidates[assignment[candidates] < 0]
        order = np.argsort(counts[candidates, label], kind="stable")[::-1]

        for patient in candidates[order]:
            needs = label_quotas[label]
            folds = np.flatnonzero(needs == needs.max())
            if len(folds) == 1:
                fold = folds[0]
            else:
                remaining_sizes = sample_quotas[folds]
                tied = np.flatnonzero(remaining_sizes == remaining_sizes.max())
                fold = folds[rng.choice(tied)]

            assignment[patient] = fold
            sample_count = samples_per_group[patient]
            sample_quotas[fold] -= sample_count
            remaining_samples -= sample_count
            patient_counts = counts[patient]
            active_counts -= patient_counts
            # Keep the reference's successive floating-point decrements.
            for occurrence in range(patient_counts.max()):
                label_quotas[:, fold] -= patient_counts > occurrence

    return [np.flatnonzero(assignment == fold).tolist() for fold in range(len(ratios))]
