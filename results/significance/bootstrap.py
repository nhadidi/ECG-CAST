#!/usr/bin/env python3
"""Rebuild the paired-bootstrap significance results for Table II.

Supply one private NPZ per evaluated task. Arrays are aligned in recording and
label order and contain `targets` (recording, label) and `probabilities`
(model, seed, recording, label). One-dimensional `models`, `seeds`, `labels`
and `rows` identify those axes. The scalar string `task` records the table
task name and is part of the bootstrap random stream. If omitted, its file
stem is used. The output contains only aggregate metrics and table styles.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit, prange, set_num_threads

N_DRAWS = 1000
BOOTSTRAP_SEED = 42
UNDEFINED_AUROC = 0.5
TABLE_TASKS = (
    "Ningbo", "CPSC 2018", "CPSC-Extra", "Georgia", "Chapman", "SPH",
    "PTB-XL (all)", "ZZU pECG", "EchoNext", "PTB-XL (subclasses)",
    "PTB-XL (superclasses)",
)


@dataclass
class TaskData:
    name: str
    models: list
    seeds: list
    labels: list
    recordings: int
    packed: np.ndarray
    lengths: np.ndarray


def pack_ranks(targets, probabilities):
    """Store sorted recording indices, outcome signs, and score tie group ends."""
    models, seeds, recordings, labels = probabilities.shape
    packed = np.empty((models, seeds, labels, recordings), dtype=np.int32)
    lengths = np.zeros(labels, dtype=np.int32)
    for label in range(labels):
        y = targets[:, label]
        eligible = np.flatnonzero(~np.isnan(y))
        signs = y[eligible].astype(np.int32)
        if not signs.any() or signs.all():
            continue
        lengths[label] = len(eligible)
        scores = probabilities[:, :, :, label][:, :, eligible]
        order = np.argsort(scores, axis=-1, kind="stable")
        ordered_scores = np.take_along_axis(scores, order, axis=-1)
        group_ends = np.empty_like(order, dtype=bool)
        group_ends[..., :-1] = ordered_scores[..., :-1] != ordered_scores[..., 1:]
        group_ends[..., -1] = True
        # Low bits carry sign and tie boundary. Remaining bits store the row.
        packed[:, :, label, :len(eligible)] = (
            (eligible[order] << 2) | signs[order] | (group_ends << 1)
        )
    return packed, lengths


@njit
def macro_auc(packed, lengths, weights):
    total = 0.0
    for label, length in enumerate(lengths):
        prior_negative = np.int64(0)
        prior_positive = np.int64(0)
        group_negative = np.int64(0)
        group_positive = np.int64(0)
        concordance_twice = np.int64(0)
        for index in range(length):
            item = packed[label, index]
            weight = weights[item >> 2]
            if item & 1:
                group_positive += weight
            else:
                group_negative += weight
            if item & 2:
                concordance_twice += group_positive * (2 * prior_negative + group_negative)
                prior_positive += group_positive
                prior_negative += group_negative
                group_positive = 0
                group_negative = 0
        if prior_positive and prior_negative:
            total += concordance_twice / (2 * prior_positive * prior_negative)
        else:
            total += UNDEFINED_AUROC
    return total / len(lengths)


@njit(parallel=True)
def bootstrap_differences(reference, competitor, lengths, multiplicities):
    means = np.empty(len(multiplicities), dtype=np.float64)
    for draw in prange(len(multiplicities)):
        reference_total = 0.0
        competitor_total = 0.0
        for seed in range(len(reference)):
            reference_total += macro_auc(reference[seed], lengths, multiplicities[draw])
            competitor_total += macro_auc(competitor[seed], lengths, multiplicities[draw])
        means[draw] = (reference_total - competitor_total) / len(reference)
    return means


def points(data):
    weights = np.ones(data.recordings, dtype=np.int32)
    return np.array([[macro_auc(model, data.lengths, weights) for model in seed_models]
                     for seed_models in data.packed])


def input_names(archive, key):
    values = archive[key]
    if values.ndim != 1 or values.dtype.kind not in "US":
        raise ValueError(f"{key} must be a one-dimensional non-object string array")
    names = values.astype(str).tolist()
    if len(set(names)) != len(names) or not all(names):
        raise ValueError(f"{key} must have distinct nonempty values")
    return names


def read_task(path):
    with np.load(path, allow_pickle=False) as archive:
        models = input_names(archive, "models")
        labels = input_names(archive, "labels")
        seed_array = archive["seeds"]
        if seed_array.ndim != 1 or seed_array.dtype.kind not in "iu":
            raise ValueError(f"{path.name}: expected integer seed vector")
        seeds = seed_array.tolist()
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{path.name}: duplicate training seeds")
        targets, probabilities = archive["targets"], archive["probabilities"]
        rows = archive["rows"]
        if targets.ndim != 2 or rows.ndim != 1:
            raise ValueError(f"{path.name}: expected two-dimensional targets and a row vector")
        recordings = len(targets)
        expected = (len(models), len(seeds), recordings, len(labels))
        if len(models) < 2 or not seeds or not labels or not recordings:
            raise ValueError(f"{path.name}: missing models, seeds, labels or recordings")
        if probabilities.shape != expected or targets.shape != expected[2:]:
            raise ValueError(f"{path.name}: expected probabilities of shape {expected}")
        if len(rows) != recordings or len(np.unique(rows)) != recordings:
            raise ValueError(f"{path.name}: recording rows must be unique and match predictions")
        if not np.all((targets == 0) | (targets == 1) | np.isnan(targets)):
            raise ValueError(f"{path.name}: targets must be binary or NaN")
        if (not np.isfinite(probabilities).all() or probabilities.min() < 0
                or probabilities.max() > 1):
            raise ValueError(f"{path.name}: expected finite probabilities in [0, 1]")
        name = path.stem
        if "task" in archive:
            task = archive["task"]
            if task.size != 1 or task.dtype.kind not in "US":
                raise ValueError(f"{path.name}: task must be one non-object string")
            name = str(task.astype(str).item())
    if not name:
        raise ValueError(f"{path.name}: empty task identifier")
    if recordings >= 2**29:
        raise ValueError(f"{path.name}: too many recordings for packed rank indices")
    packed, lengths = pack_ranks(targets, probabilities)
    return TaskData(name, models, seeds, labels, recordings, packed, lengths)


def comparison_rng(task, reference, competitor):
    # Reproducible across processes, input order and the choice to compute a mean row.
    names = json.dumps([BOOTSTRAP_SEED, task, *sorted((reference, competitor))]).encode("utf-8")
    seed_words = np.frombuffer(hashlib.sha256(names).digest(), dtype="<u4").copy()
    return np.random.RandomState(seed_words)


def row_multiplicities(recordings, draws, rng):
    counts = np.empty((draws, recordings), dtype=np.int32)
    for draw in range(draws):
        sample = rng.randint(recordings, size=recordings)
        counts[draw] = np.bincount(sample, minlength=recordings)
    return counts


def paired_draws(data, reference, competitor):
    rng = comparison_rng(data.name, data.models[reference], data.models[competitor])
    counts = row_multiplicities(data.recordings, N_DRAWS, rng)
    return bootstrap_differences(data.packed[reference], data.packed[competitor],
                                 data.lengths, counts)


def interval(draws, point_difference):
    # The upstream helper converts replicate scores to float32 before percentiles.
    centered = np.asarray(draws, dtype=np.float32).astype(np.float64) - point_difference
    return (point_difference + np.percentile(centered, [2.5, 97.5])).tolist()


def leaderboard(task, models, seeds, seed_scores, reference, comparisons, **metadata):
    means = seed_scores.mean(axis=1)
    ordered = sorted(range(len(models)), key=lambda i: means[i], reverse=True)
    assert ordered[0] == reference
    rows = []
    for model_index in ordered:
        difference = float(means[reference] - means[model_index])
        if model_index == reference:
            low, high = 0.0, 0.0
            style = "bold_underline"
        else:
            low, high = interval(comparisons[model_index], difference)
            style = "bold" if low <= 0 <= high else "plain"
        rows.append({
            "model": models[model_index],
            "macro_auroc": float(means[model_index]),
            "seed_macro_aurocs": {str(seed): float(value)
                                   for seed, value in zip(seeds, seed_scores[model_index])},
            "reference_minus_model": difference,
            "ci95_low": low,
            "ci95_high": high,
            "style": style,
        })
    return {"task": task, "reference_model": models[reference], "models": rows, **metadata}


def analyze(inputs):
    tasks = []
    seen = set()
    grid = None
    for path in inputs:
        data = read_task(path)
        current_grid = data.models, data.seeds
        if grid is None:
            grid = current_grid
        if current_grid != grid:
            raise ValueError(f"{path.name}: model or seed order differs across archives")
        if data.name in seen:
            raise ValueError(f"Duplicate task {data.name}")
        seen.add(data.name)
        scores = points(data)
        reference = int(np.argmax(scores.mean(axis=1)))
        print(f"Bootstrapping {data.name} ({data.recordings} recordings)", file=sys.stderr, flush=True)
        comparisons = {index: paired_draws(data, reference, index)
                       for index in range(len(data.models)) if index != reference}
        tasks.append(leaderboard(data.name, data.models, data.seeds, scores, reference,
                                 comparisons, test_records=data.recordings, label_count=len(data.labels)))
        del data

    order = {name: index for index, name in enumerate(TABLE_TASKS)}
    tasks.sort(key=lambda row: (order.get(row["task"], len(order)), row["task"]))
    return {
        "protocol": {
            "bootstrap_draws": N_DRAWS,
            "bootstrap_unit": "ECG recording",
            "resampling": "N with replacement, paired across both models and all training seeds",
            "random_seed": BOOTSTRAP_SEED,
            "random_stream": "RandomState keyed by task and unordered model pair",
            "statistic": "arithmetic mean of seed-wise, unweighted label-macro AUROCs",
            "undefined_auroc": UNDEFINED_AUROC,
            "comparison": "unrounded point-best minus each candidate",
            "interval": "2.5th and 97.5th percentiles of paired bootstrap differences",
            "multiple_comparison_correction": None,
            "reference": "https://arxiv.org/html/2509.25095v2#S3.SS3",
        },
        "tasks": tasks,
    }


def write_csv(path, result):
    cols = (
        "task", "reference_model", "model", "macro_auroc", "seed_macro_aurocs",
        "reference_minus_model", "ci95_low", "ci95_high", "style",
    )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for task in result["tasks"]:
            for model in task["models"]:
                writer.writerow({
                    "task": task["task"], "reference_model": task["reference_model"],
                    **model, "seed_macro_aurocs": json.dumps(model["seed_macro_aurocs"]),
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True,
                        help="Aligned private NPZ archive for each task")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON output")
    parser.add_argument("--csv", type=Path, help="Optional flat table output")
    parser.add_argument("--threads", type=int, default=4, help="Numba worker count")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    set_num_threads(args.threads)
    result = analyze(args.input)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.csv:
        write_csv(args.csv, result)


if __name__ == "__main__":
    main()
