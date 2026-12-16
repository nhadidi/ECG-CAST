"""Crop native500Hz PTB-XL first, then downsample directly to250Hz."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import resampy

from .common import (
    checked_entry,
    identity,
    new_directory,
    sha,
    upstream_code,
    write_json,
)

from ecg_cast.paths import CONFIGS

HASHES = CONFIGS / "benchmarks/data/ptbxl-input-fingerprints.json"
STARTS = (0, 1250, 2500, 3750)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--bind-existing",
        action="store_true",
        help="Verify and link the native files and existing original 250 Hz caches",
    )
    args = parser.parse_args(argv)
    if not args.bind_existing and args.upstream is None:
        parser.error("--upstream is required when generating caches")
    if not args.bind_existing and resampy.__version__ != "0.4.3":
        parser.error("Cache generation requires resampy==0.4.3")
    root = args.output_root.resolve()
    input_dir = args.source_dir.resolve(strict=True)
    if input_dir.is_relative_to(root) or root.is_relative_to(input_dir):
        parser.error("Source and output must be separate directories")
    code = None if args.bind_existing else upstream_code(args.upstream)
    expected = json.loads(HASHES.read_text())
    input_hashes = expected["native"].copy()
    if args.bind_existing:
        input_hashes.update(expected["caches"])
    files = {
        name: checked_entry(input_dir / name, digest)
        for name, digest in input_hashes.items()
    }

    new_directory(root)
    data = root / "data/processed"
    data.mkdir(parents=True)
    for name in files:
        (data / name).symlink_to((input_dir / name).resolve(strict=True))
    if code is not None:
        build_caches(data, code, files, expected["caches"], args.workers)
    for name, item in files.items():
        if identity(data / name) != item["file_identity"]:
            raise ValueError(f"Input changed during preparation: {name}")
    write_json(
        root / "reports/input_lock.json",
        {
            "data_files": files,
            "source_hz": 500,
            "model_hz": 250,
        },
    )
    print(
        json.dumps({"event": "inputs_ready", "source_hz": 500, "model_hz": 250}),
        flush=True,
    )


def build_caches(data, code, files, expected, workers):
    raw = np.load(data / "signals.npy", mmap_mode="r")
    assert raw.shape == (21799, 5000, 12) and raw.dtype == np.float32
    with np.load(data / "splits.npz", allow_pickle=False) as archive:
        splits = {split: archive[split] for split in ("validation", "test")}
    source = code / "clinical_ts/data/time_series_dataset_transforms.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "Resample"
    )
    namespace = {"resampy": resampy}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    official = namespace["Resample"](500, 250)
    resampy.resample(raw[0, :1250].copy(), 500, 250, axis=0)
    started = time.time()
    receipts = {}
    for split in ["validation", "test"]:
        ids = splits[split]
        temp = data / f"{split}_crops.tmp.npy"
        out = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.float32, shape=(len(ids), 4, 625, 12)
        )

        def calculate(item):
            position, row = item
            result = np.stack(
                [
                    resampy.resample(
                        raw[row, start : start + 1250].copy(), 500, 250, axis=0
                    )
                    for start in STARTS
                ]
            )
            assert result.shape == (4, 625, 12) and np.isfinite(result).all()
            return position, result

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for done, (position, value) in enumerate(
                executor.map(calculate, enumerate(ids)), 1
            ):
                out[position] = value
                if done % 200 == 0 or done == len(ids):
                    print(
                        json.dumps(
                            {
                                "event": "cache_progress",
                                "split": split,
                                "records": done,
                                "total": len(ids),
                                "seconds": round(time.time() - started, 1),
                            }
                        ),
                        flush=True,
                    )
        out.flush()
        checks = []
        for position in [0, len(ids) // 2, len(ids) - 1]:
            for window, start in enumerate(STARTS):
                official_result = official(
                    (
                        raw[ids[position], start : start + 1250].copy(),
                        None,
                        None,
                        None,
                        None,
                    )
                )[0]
                np.testing.assert_array_equal(out[position, window], official_result)
                checks.append([position, window])
        del out
        path = data / f"{split}_crops.npy"
        temp.replace(path)
        files[path.name] = checked_entry(path, expected[path.name])
        receipts[split] = {
            "shape": [len(ids), 4, 625, 12],
            "official_transform_bitwise_checks": checks,
        }
    provenance = {
        "source_sampling_rate": 500,
        "model_sampling_rate": 250,
        "source_signal_sha256": files["signals.npy"]["sha256"],
        "source_path": str((data / "signals.npy").resolve()),
        "raw_crop_samples": 1250,
        "output_samples": 625,
        "crop_starts500Hz": STARTS,
        "filter": "resampy0.4.3 kaiser_best",
        "normalization": "none",
        "order": "crop500Hz then resample500to250",
        "official_resampler_source_sha256": sha(source),
        "prepare_script_sha256": sha(Path(__file__)),
        "cache_receipts": receipts,
        "seconds": time.time() - started,
        "100Hz_waveforms_used": False,
    }
    write_json(data / "provenance250.json", provenance)
    path = data / "provenance250.json"
    files[path.name] = {"sha256": sha(path), "file_identity": identity(path)}


if __name__ == "__main__":
    main()
