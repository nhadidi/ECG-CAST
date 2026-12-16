#!/usr/bin/env python3
"""Prepare raw 500 Hz PTB-XL for the supervised S4 baseline.

No signal standardization or full-record downsampling is performed. Author
functions determine labels and canonical lead order. Model crops must be cut
from these raw recordings BEFORE the 500→100 Hz resampy transform.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
from pathlib import Path
import time
import numpy as np
import pandas as pd
import wfdb

from .common import (
    UPSTREAM_COMMIT,
    new_directory,
    sha as sha256,
    upstream_code,
    write_json,
)

SPLITS = ("train", "validation", "test")


def upstream_functions(source):
    tree = ast.parse(source.read_text())
    wanted = {"map_and_filter_labels", "resample_data"}
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    namespace = {"np": np, "pd": pd}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace
    )
    canonical = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "channel_stoi_canonical"
            for t in n.targets
        )
    )
    namespace["channel_stoi_canonical"] = ast.literal_eval(canonical.value)
    prepare = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_data_ptb_xl"
    )
    branch = next(n for n in prepare.body if isinstance(n, ast.If))
    prefix = []
    for node in branch.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "filenames" for t in node.targets
        ):
            break
        prefix.append(node)
    namespace["_label_prefix"] = compile(
        ast.Module(body=prefix, type_ignores=[]), str(source), "exec"
    )
    return namespace


def labels_and_metadata(raw_dir, output, functions, previous):
    namespace = dict(functions, data_path=raw_dir, min_cnt=10)
    # Execute the exact label-construction prefix of prepare_data_ptb_xl; the
    # excluded tail only loads/saves waveforms and descriptive dataset statistics.
    exec(namespace["_label_prefix"], namespace)
    frame = namespace["df_ptb_xl"]
    vocab = namespace["lbl_itos_ptb_xl"]
    assert (
        len(frame) == 21799 and frame.index.is_unique and frame.patient_id.notna().all()
    )
    assert set(frame.strat_fold) == set(range(1, 11))
    classes = vocab["label_all"].tolist()
    assert classes == vocab["label_all_filtered"].tolist()
    assert len(classes) == 71
    codes = [
        ast.literal_eval(value)
        for value in pd.read_csv(raw_dir / "ptbxl_database.csv").scp_codes
    ]
    counts = Counter(key for item in codes for key in item)
    independent_classes = sorted(key for key, count in counts.items() if count >= 10)
    assert classes == independent_classes
    targets = np.zeros((len(frame), len(classes)), dtype=np.float32)
    for row, indices in enumerate(frame.label_all_filtered_numeric):
        targets[row, indices] = 1
    independent_targets = np.asarray(
        [[int(label in item) for label in classes] for item in codes], dtype=np.float32
    )
    np.testing.assert_array_equal(targets, independent_targets)
    frame["split"] = [
        "train" if f <= 8 else "validation" if f == 9 else "test"
        for f in frame.strat_fold
    ]
    splits = {name: np.flatnonzero(frame.split.to_numpy() == name) for name in SPLITS}
    assert {name: len(idx) for name, idx in splits.items()} == {
        "train": 17418,
        "validation": 2183,
        "test": 2198,
    }
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1 :]:
            assert not set(frame.loc[frame.split == first, "patient_id"]) & set(
                frame.loc[frame.split == second, "patient_id"]
            )
    records = frame[["patient_id", "strat_fold", "split", "filename_hr"]].reset_index()
    records.insert(0, "row_index", np.arange(len(records)))
    records.to_csv(output / "records.csv", index=False)
    np.save(output / "targets.npy", targets)
    np.savez(output / "splits.npz", **splits)
    for name, indices in splits.items():
        np.save(output / f"{name}_indices.npy", indices)
    write_json(output / "classes.json", classes)
    groups = {"all": list(range(len(classes)))}
    for group, label_name in [
        ("diagnostic", "label_diag"),
        ("form", "label_form"),
        ("rhythm", "label_rhythm"),
    ]:
        groups[group] = [classes.index(name) for name in vocab[label_name].tolist()]
    write_json(output / "class_groups.json", groups)
    write_json(
        output / "label_vocabulary.json",
        {key: values.tolist() for key, values in vocab.items()},
    )
    statements = pd.read_csv(raw_dir / "scp_statements.csv", index_col=0)
    mappings = {
        name: {
            str(code): str(row[column])
            for code, row in statements.iterrows()
            if row.diagnostic > 0 and isinstance(row[column], str)
        }
        for name, column in [
            ("superclass", "diagnostic_class"),
            ("subclass", "diagnostic_subclass"),
        ]
    }
    write_json(output / "diagnostic_mappings.json", mappings)
    parity = {
        "exact_upstream_label_helper": True,
        "independent_all_key_targets_equal": True,
        "zero_likelihood_keys_are_positive": True,
        "cutoff": "global recording count >=10",
        "previous_project_labels_equal": None,
        "previous_project_recordings_splits_equal": None,
    }
    if previous is not None:
        previous_records = pd.read_csv(previous / "records.csv")
        np.testing.assert_array_equal(records.ecg_id, previous_records.ecg_id)
        np.testing.assert_array_equal(records.patient_id, previous_records.patient_id)
        np.testing.assert_array_equal(records.strat_fold, previous_records.strat_fold)
        assert classes == json.loads((previous / "classes.json").read_text())
        np.testing.assert_array_equal(targets, np.load(previous / "targets.npy"))
        with np.load(previous / "splits.npz") as previous_splits:
            for name in SPLITS:
                np.testing.assert_array_equal(splits[name], previous_splits[name])
        parity.update(
            previous_project_labels_equal=True,
            previous_project_recordings_splits_equal=True,
        )
    return frame, classes, groups, splits, parity


def check_resampling(raw_dir, signals, frame, functions, transform_source):
    import resampy
    from importlib.metadata import version

    # Compile the exact author's on-the-fly transform without importing Torch or
    # unrelated data/model packages. It operates on channels-last physical mV.
    tree = ast.parse(transform_source.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Resample"
    )
    namespace = {"resampy": resampy}
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]), str(transform_source), "exec"
        ),
        namespace,
    )
    transform = namespace["Resample"](500, 100)
    functions["resample_data"].__globals__["resampy"] = resampy
    checks = []
    for index in (0, 100, 1000):
        physical, header = wfdb.rdsamp(str(raw_dir / frame.iloc[index].filename_hr))
        official = functions["resample_data"](
            physical,
            header["sig_name"],
            500,
            500,
            channels=12,
            channel_stoi=functions["channel_stoi_canonical"],
        )
        np.testing.assert_array_equal(official, signals[index])
        for start in (0, 97, 1250, 2500, 3749, 3750):
            crop = signals[index, start : start + 1250, :].copy()
            result = transform((crop, None, None, None, None))[0]
            independent = resampy.resample(crop, 500, 100, axis=0)
            np.testing.assert_array_equal(result, independent)
            assert (
                result.shape == (250, 12)
                and result.dtype == np.float32
                and np.isfinite(result).all()
            )
            checks.append(
                {
                    "row_index": index,
                    "raw_start": start,
                    "shape": list(result.shape),
                    "byte_equal": True,
                    "resampled_crop_sha256": hashlib.sha256(
                        result.tobytes()
                    ).hexdigest(),
                }
            )
    # A whole-record downsample then slice uses different filter boundary context;
    # assert that replacing the required crop-first path would actually change data.
    crop_first = resampy.resample(signals[0, 1250:2500, :].copy(), 500, 100, axis=0)
    full_first = resampy.resample(signals[0].copy(), 500, 100, axis=0)[250:500, :]
    difference = float(np.max(np.abs(crop_first - full_first)))
    assert difference > 0
    return {
        "resampy_version": version("resampy"),
        "upstream_transform_sha256": sha256(transform_source),
        "same_rate_author_lead_mapping_bitwise_equal": True,
        "crop_then_resample_checks": checks,
        "forbidden_full_record_resample_then_crop_max_abs_difference_example": difference,
        "raw_training_crop_start_inclusive_range": [0, 3749],
        "evaluation_crop_starts": [0, 1250, 2500, 3750],
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument(
        "--previous-preparation",
        type=Path,
        default=os.environ.get("PTBXL_PREVIOUS_PREPARATION"),
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--labels-only", action="store_true")
    args = p.parse_args(argv)
    code = upstream_code(args.upstream)
    source = code / "clinical_ts/utils/ecg_utils.py"
    new_directory(args.output_dir)
    functions = upstream_functions(source)
    frame, classes, groups, splits, label_parity = labels_and_metadata(
        args.raw_dir, args.output_dir, functions, args.previous_preparation
    )
    if args.labels_only:
        print(
            json.dumps(
                {
                    "stage": "labels_ready",
                    "classes": len(classes),
                    "label_checks": label_parity,
                }
            ),
            flush=True,
        )
        return
    started = time.time()
    temporary = args.output_dir / "signals.npy.part"
    signals = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(len(frame), 5000, 12)
    )
    canonical = functions["channel_stoi_canonical"]
    lead_order = [
        name
        for name, index in sorted(canonical.items(), key=lambda pair: pair[1])
        if index < 12
    ]

    def load(item):
        index, filename = item
        physical, header = wfdb.rdsamp(str(args.raw_dir / filename))
        assert (
            physical.shape == (5000, 12)
            and header["fs"] == 500
            and header["n_sig"] == 12
        ), filename
        assert np.isfinite(physical).all() and header["units"] == ["mV"] * 12, filename
        source_order = [lead.lower() for lead in header["sig_name"]]
        assert set(source_order) == set(lead_order), filename
        # Same-rate resampy.resample returns an unchanged copy, so map/cast directly.
        result = np.zeros((5000, 12), dtype=np.float32)
        for source_column, name in enumerate(source_order):
            result[:, canonical[name]] = physical[:, source_column].astype(np.float32)
        return index, result

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for completed, (index, recording) in enumerate(
            executor.map(load, enumerate(frame.filename_hr)), 1
        ):
            signals[index] = recording
            if completed % 2000 == 0 or completed == len(frame):
                print(
                    json.dumps(
                        {
                            "stage": "waveforms",
                            "recordings": completed,
                            "total": len(frame),
                            "seconds": round(time.time() - started, 1),
                        }
                    ),
                    flush=True,
                )
    signals.flush()
    resampling = check_resampling(
        args.raw_dir,
        signals,
        frame,
        functions,
        code / "clinical_ts/data/time_series_dataset_transforms.py",
    )
    write_json(args.output_dir / "resampling_checks.json", resampling)
    del signals
    temporary.replace(args.output_dir / "signals.npy")
    with np.load(args.output_dir / "splits.npz") as loaded:
        for name in SPLITS:
            np.testing.assert_array_equal(loaded[name], splits[name])
    provenance = {
        "dataset": "PTB-XL",
        "version": "1.0.3",
        "version_evidence": "pinned official upstream README.md line20 explicitly links https://physionet.org/content/ptb-xl/1.0.3/",
        "upstream_commit": UPSTREAM_COMMIT,
        "task": "all71",
        "raw_sampling_rate": 500,
        "shape": [len(frame), 5000, 12],
        "dtype": "float32",
        "units": "mV",
        "normalization": "none",
        "full_record_downsampling": "none",
        "lead_order": lead_order,
        "crop_then_resample_protocol": {
            "raw_crop_samples": 1250,
            "target_sampling_rate": 100,
            "output_samples": 250,
            "training_start_inclusive_range": [0, 3749],
            "evaluation_starts": [0, 1250, 2500, 3750],
            "recording_prediction_aggregation": "arithmetic mean of four sigmoid probabilities",
        },
        "recordings": len(frame),
        "patients": int(frame.patient_id.nunique()),
        "class_count": len(classes),
        "split_sizes": {name: len(indices) for name, indices in splits.items()},
        "class_group_counts": {name: len(indices) for name, indices in groups.items()},
        "patient_disjointness_asserted": True,
        "waveform_shape_units_leads_and_finiteness_asserted": True,
        "label_checks": label_parity,
        "crop_resampling_checks_passed": True,
        "metadata_sha256": sha256(args.raw_dir / "ptbxl_database.csv"),
        "scp_statements_sha256": sha256(args.raw_dir / "scp_statements.csv"),
        "upstream_ecg_utils_sha256": sha256(source),
        "preparation_script_sha256": sha256(Path(__file__)),
        "signals_sha256": sha256(args.output_dir / "signals.npy"),
        "targets_sha256": sha256(args.output_dir / "targets.npy"),
        "classes_sha256": sha256(args.output_dir / "classes.json"),
        "records_sha256": sha256(args.output_dir / "records.csv"),
        "seconds": time.time() - started,
    }
    write_json(args.output_dir / "provenance.json", provenance)
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
