#!/usr/bin/env python3
"""Cache the fixed four crop-first/resampy evaluation inputs bitwise faithfully."""
from __future__ import annotations
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
from pathlib import Path
import time
import numpy as np
import resampy

from .common import sha as sha256, upstream_code

STARTS = (0, 1250, 2500, 3750)


def official_transform(code):
    source = code / "clinical_ts/data/time_series_dataset_transforms.py"
    node = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Resample"
    )
    namespace = {"resampy": resampy}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["Resample"](500, 100), sha256(source)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    assert resampy.__version__ == "0.4.3", resampy.__version__
    assert (
        inspect.signature(resampy.resample).parameters["filter"].default
        == "kaiser_best"
    )
    if any(
        (args.processed_dir / f"{split}_crops.npy").exists()
        for split in ("validation", "test")
    ):
        raise ValueError(
            "Use a separate native preparation directory for the 100 Hz cache"
        )
    signals = np.load(args.processed_dir / "signals.npy", mmap_mode="r")
    assert signals.shape == (21799, 5000, 12) and signals.dtype == np.float32
    splits = np.load(args.processed_dir / "splits.npz")
    transform, source_hash = official_transform(upstream_code(args.upstream))
    # Warm up Numba before concurrent calls; this changes no input values.
    transform((signals[0, :1250, :].copy(), None, None, None, None))
    provenance = json.loads((args.processed_dir / "provenance.json").read_text())
    receipt = {
        "protocol": {
            "source_array": "signals.npy",
            "source_sha256": provenance["signals_sha256"],
            "split_indices": "splits.npz",
            "split_indices_sha256": sha256(args.processed_dir / "splits.npz"),
            "resampy_version": resampy.__version__,
            "filter": "kaiser_best",
            "source_sampling_rate": 500,
            "target_sampling_rate": 100,
            "raw_crop_length": 1250,
            "raw_crop_starts": list(STARTS),
            "dtype": "float32",
            "axis_order": ["recording", "crop", "time", "lead"],
            "normalization": "none",
            "upstream_transform_sha256": source_hash,
        },
        "splits": {},
    }
    started = time.time()
    for split in ("validation", "test"):
        indices = splits[split]
        temporary = args.processed_dir / f"{split}_crops.npy.part"
        cached = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float32, shape=(len(indices), 4, 250, 12)
        )

        def calculate(item):
            position, row_index = item
            result = np.stack(
                [
                    resampy.resample(
                        signals[row_index, start : start + 1250, :].copy(),
                        500,
                        100,
                        axis=0,
                    )
                    for start in STARTS
                ]
            )
            assert (
                result.shape == (4, 250, 12)
                and result.dtype == np.float32
                and np.isfinite(result).all()
            )
            return position, result

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for completed, (position, result) in enumerate(
                executor.map(calculate, enumerate(indices)), 1
            ):
                cached[position] = result
                if completed % 500 == 0 or completed == len(indices):
                    print(
                        json.dumps(
                            {
                                "stage": "evaluation_cache",
                                "split": split,
                                "recordings": completed,
                                "total": len(indices),
                                "seconds": round(time.time() - started, 1),
                            }
                        ),
                        flush=True,
                    )
        cached.flush()
        checks = []
        # Independent check invokes the author's actual transform implementation,
        # rather than the direct resampy call used by the cache builder.
        for position in sorted(set([0, 1, len(indices) // 2, len(indices) - 1])):
            row_index = int(indices[position])
            for crop_index, start in enumerate(STARTS):
                actual = transform(
                    (
                        signals[row_index, start : start + 1250, :].copy(),
                        None,
                        None,
                        None,
                        None,
                    )
                )[0]
                np.testing.assert_array_equal(cached[position, crop_index], actual)
                assert cached[position, crop_index].tobytes() == actual.tobytes()
                checks.append(
                    {
                        "split_position": position,
                        "row_index": row_index,
                        "crop_index": crop_index,
                        "raw_start": start,
                        "bitwise_equal_to_official_transform": True,
                    }
                )
        del cached
        target = args.processed_dir / f"{split}_crops.npy"
        temporary.replace(target)
        np.save(args.processed_dir / f"{split}_crop_record_indices.npy", indices)
        receipt["splits"][split] = {
            "array": target.name,
            "shape": [len(indices), 4, 250, 12],
            "sha256": sha256(target),
            "recording_row_indices_file": f"{split}_crop_record_indices.npy",
            "recording_order": f"exactly splits.npz[{split!r}]",
            "independent_official_transform_checks": checks,
        }
    receipt["seconds"] = time.time() - started
    receipt["cache_script_sha256"] = sha256(Path(__file__))
    (args.processed_dir / "evaluation_cache_provenance.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
