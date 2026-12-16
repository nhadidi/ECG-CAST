"""Run official CPSC-Extra preparation and task filter, then freeze both rate views."""
import argparse, ast, json, runpy, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import resampy
from tqdm.auto import tqdm
from .verification import (
    PREFIX,
    RUNTIME_FILES,
    bind_prepared,
    check,
    identity,
    new_root,
    sha,
    upstream_code,
    verify_release,
    write_json,
)

STUDY_SHA = {
    "class_groups.json": "e288341918d54321f3fd2db765dc6374381d2406eb683169101a994602ef995b",
    "classes.json": "b4257d2554c12e9446f91319d34eb5eca7e68912b90fa1972ff85d5907c3a391",
    "records.csv": "4fc107e4978d98d1fc3362bd859dc4b94a9728ea260ad7dc4298410bdca0b1c7",
    "splits.npz": "f752931c6ad41499582e9d0f8554d5f996c30e01111d0b56224449d080f24a52",
    "targets.npy": "72ceb86c18f369133bed04d94b9d7572615f0f8ceca5f76105378fa9d398a730",
    "validation_100_map.npz": "a78c57a522250ee6c5691a6801e4108d89adb3311ebe67772b072e88fc221abb",
    "validation_100_windows.npy": "ca61f827425b609b97038ecde2536f83583a7402af4940a0dbbc1e5fe14fca3a",
    "test_100_map.npz": "a4ba655061ac3b42c67a60582f1394513b6593c8693bd887a731ad9fb3b5e83d",
    "test_100_windows.npy": "a29421a793de8e7a00506d21dc56573255cdc0abf1f6c6e0f6d8396b25beebab",
    "validation_250_map.npz": "a78c57a522250ee6c5691a6801e4108d89adb3311ebe67772b072e88fc221abb",
    "validation_250_windows.npy": "a969331664bc8c21e90fb37ab1d92a10d975d0cfb32e1fcbd7e0b2747a15ec76",
    "test_250_map.npz": "a4ba655061ac3b42c67a60582f1394513b6593c8693bd887a731ad9fb3b5e83d",
    "test_250_windows.npy": "1c5dba42cebf1825c04afc5a28a26b15e1bc17317e2e4ae27a39207f983a23af",
}

CHANNELS = {
    "i": 0,
    "ii": 1,
    "iii": 2,
    "avr": 3,
    "avl": 4,
    "avf": 5,
    "v1": 6,
    "v2": 7,
    "v3": 8,
    "v4": 9,
    "v5": 10,
    "v6": 11,
}


def extract(path, name):
    return next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


class SortedPath:
    def __init__(self, path, mapping):
        self.path = path
        self.mapping = mapping

    def __truediv__(self, name):
        if name == "Label mappings 2021.xlsx":
            return self.mapping
        return self.path / name

    def glob(self, pattern):
        return sorted(self.path.glob(pattern))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--sha256-manifest", type=Path)
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="threads for input checksum verification",
    )
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--original-lock", type=Path)
    args = parser.parse_args(argv)
    root = args.output_root.resolve()
    if args.prepared_dir is not None:
        if args.original_lock is None:
            parser.error("--prepared-dir requires --original-lock")
        if any(
            value is not None
            for value in (args.raw_dir, args.sha256_manifest, args.upstream)
        ):
            parser.error("Choose either raw preparation or prepared-data binding")
        bind_prepared(args.prepared_dir.resolve(strict=True), root, args.original_lock)
        print(
            json.dumps(dict(event="inputs_ready", task_records=3441, n_labels=33)),
            flush=True,
        )
        return
    if any(
        value is None for value in (args.upstream, args.raw_dir, args.sha256_manifest)
    ):
        parser.error(
            "Raw preparation requires --upstream, --raw-dir and --sha256-manifest"
        )
    if resampy.__version__ != "0.4.3":
        parser.error("Preparation requires resampy==0.4.3")
    prepare(
        root,
        args.raw_dir.resolve(strict=True),
        upstream_code(args.upstream),
        args.sha256_manifest,
        args.workers,
    )


def prepare(root, raw, runner, manifest, workers):
    import wfdb

    started = time.time()
    receipt = verify_release(raw, manifest, workers)
    new_root(root, raw)
    data = root / PREFIX
    data.mkdir(parents=True)
    download_receipt = root / "reports/download_receipt.json"
    write_json(download_receipt, receipt)
    vendor = runner / "clinical_ts"
    source = vendor / "utils/ecg_utils.py"
    mapping = runner.parent / "Label mappings 2021.xlsx"
    stratify = runpy.run_path(str(vendor / "utils/stratify.py"))["stratify"]
    transform = vendor / "data/time_series_dataset_transforms.py"
    resample = next(
        n
        for n in ast.parse(transform.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "Resample"
    )
    transforms = {"resampy": resampy}
    exec(
        compile(ast.Module(body=[resample], type_ignores=[]), str(transform), "exec"),
        transforms,
    )
    Resample = transforms["Resample"]
    namespace = runpy.run_path(str(vendor / "data/time_series_dataset_utils.py"))
    namespace.update(
        np=np,
        pd=pd,
        Path=Path,
        wfdb=wfdb,
        resampy=resampy,
        tqdm=tqdm,
        stratify=stratify,
        channel_stoi_canonical=CHANNELS,
    )
    nodes = [
        extract(source, name)
        for name in [
            "resample_data",
            "map_and_filter_labels",
            "prepare_data_cpsc_extra",
        ]
    ]
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace
    )
    native = data / "native500"
    df, vocab, mean, std = namespace["prepare_data_cpsc_extra"](
        data_path=SortedPath(raw, mapping), target_folder=native, target_fs=500
    )
    prepared_ids = df.data.map(lambda p: Path(p).stem).tolist()
    assert len(set(prepared_ids)) == len(df)
    full_label_counts = {
        str(k): int(v)
        for k, v in zip(
            *np.unique([x for xs in df.label for x in xs], return_counts=True)
        )
    }
    # Execute the exact downstream branch too: it removes ECGs shorter than5000
    # raw samples AFTER min-count labels and stratified folds have been generated.
    enc = extract(runner / "main_lite_base.py", "multihot_encode")
    cls = next(
        n
        for n in ast.parse((runner / "main_lite_ecg.py").read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "Main_Lite_ECG"
    )
    setup = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "setup_dataset"
    )
    ns = {"np": np}
    exec(
        compile(
            ast.Module(body=[enc, setup], type_ignores=[]),
            "original_CPSC_task_filter",
            "exec",
        ),
        ns,
    )
    mapped, labels, _, _ = ns["setup_dataset"](
        SimpleNamespace(hparams=SimpleNamespace(finetune_dataset="cpsc_extra")),
        native,
        df.copy(),
        vocab,
        mean,
        std,
    )
    labels = labels.tolist()
    assert len(labels) == 33, labels
    removed_short = [Path(p).stem for p in df.loc[~df.index.isin(mapped.index), "data"]]
    mapped = mapped.copy().reset_index(drop=True)
    mapped["record_id"] = mapped.data.map(lambda p: Path(p).stem)
    assert (
        mapped.strat_fold.isin(range(10)).all() and (mapped.data_length >= 5000).all()
    )
    targets = np.stack(mapped.label).astype(np.float32)
    np.save(data / "targets.npy", targets)
    records = pd.DataFrame(
        dict(
            record_id=mapped.record_id,
            length500=mapped.data_length.astype(int),
            strat_fold=mapped.strat_fold.astype(int),
            age=mapped.age,
            sex=mapped.sex,
        )
    )
    records.to_csv(data / "records.csv", index=False)
    write_json(data / "classes.json", labels)
    write_json(data / "class_groups.json", {"all": list(range(33))})
    splits = {
        "train": np.flatnonzero(records.strat_fold.to_numpy() < 8),
        "validation": np.flatnonzero(records.strat_fold.to_numpy() == 8),
        "test": np.flatnonzero(records.strat_fold.to_numpy() == 9),
    }
    assert len(set(np.concatenate(list(splits.values())))) == len(records)
    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 2755,
        "validation": 341,
        "test": 345,
    }
    np.savez(data / "splits.npz", **splits)
    mapped.to_pickle(data / "task_frame.pkl")
    summaries = []
    for name in RUNTIME_FILES[:5]:
        check(data / name, STUDY_SHA[name])
    for split, rows in splits.items():
        summary = dict(
            split=split,
            records=len(rows),
            positive_label_records=int((targets[rows].sum(1) > 0).sum()),
            all_negative_records=int((targets[rows].sum(1) == 0).sum()),
            folds=sorted(records.iloc[rows].strat_fold.unique().tolist()),
            positive_counts=targets[rows].sum(0).astype(int).tolist(),
            min_seconds=float(records.iloc[rows].length500.min() / 500),
            max_seconds=float(records.iloc[rows].length500.max() / 500),
        )
        summaries.append(summary)
        if split == "train":
            continue
        for hz in [100, 250]:
            count = int((records.iloc[rows].length500 // 1250).sum())
            temp = data / f"{split}_{hz}_windows.tmp.npy"
            cache = np.lib.format.open_memmap(
                temp, mode="w+", dtype=np.float32, shape=(count, 12, round(2.5 * hz))
            )
            maps = []
            starts = []
            cursor = 0
            checks = []
            official = Resample(500, hz)
            for local, row in enumerate(rows):
                rid = records.iloc[row].record_id
                wave = np.load(native / f"{rid}.npy", mmap_mode="r")
                assert (
                    wave.shape == (int(records.iloc[row].length500), 12)
                    and np.isfinite(wave).all()
                )
                for start in range(0, len(wave) - 1250 + 1, 1250):
                    raw = wave[start : start + 1250].copy()
                    crop = resampy.resample(raw, 500, hz, axis=0)
                    if local in [0, len(rows) // 2, len(rows) - 1] and start == 0:
                        expected = official((raw, None, None, None, None))[0]
                        np.testing.assert_array_equal(crop, expected)
                        checks.append([int(row), start])
                    cache[cursor] = crop.T
                    maps.append(local)
                    starts.append(start)
                    cursor += 1
            assert cursor == count and np.isfinite(cache).all()
            cache.flush()
            del cache
            temp.replace(data / f"{split}_{hz}_windows.npy")
            np.savez(
                data / f"{split}_{hz}_map.npz",
                record_index=np.array(maps, dtype=np.int64),
                starts500=np.array(starts, dtype=np.int64),
            )
            print(
                json.dumps(
                    dict(
                        event="evaluation_cache",
                        split=split,
                        hz=hz,
                        windows=count,
                        official_transform_bitwise_checks=checks,
                    )
                ),
                flush=True,
            )
    raw_ids = {p.stem for p in raw.glob("*.hea")}
    valid_ids = set(prepared_ids)
    # Keep all original artifacts but lock only files read by training/evaluation.
    files = {}
    for p in data.rglob("*"):
        if p.is_file():
            expected = STUDY_SHA.get(p.name) if p.parent == data else None
            files[str(p.relative_to(root))] = (
                check(p, expected)
                if expected
                else dict(sha256=sha(p), identity=identity(p))
            )
    files[str(download_receipt.relative_to(root))] = dict(
        sha256=sha(download_receipt), identity=identity(download_receipt)
    )
    info = dict(
        state="passed",
        source="PhysioNet Challenge2021 v1.0.3 CPSC-Extra",
        raw_records=3453,
        valid_waveforms=len(df),
        skipped_invalid=sorted(raw_ids - valid_ids),
        removed_shorter_than10seconds=removed_short,
        task_records=len(records),
        effective_positive_records=int((targets.sum(1) > 0).sum()),
        all_negative_records=int((targets.sum(1) == 0).sum()),
        n_labels=33,
        labels=labels,
        full_label_counts=full_label_counts,
        splits=summaries,
        source_hz=500,
        model_rates=[100, 250],
        native_waveform_order="canonical12leads, mV, unchanged author transform",
        evaluation="all complete nonoverlapping1250sample raw crops, resample each to modelHz, mean sigmoid probabilities perrecord",
        split_policy="Original10fold multilabel stratify random_seed0 on original unfiltered diagnoses; folds0-7train,8validation,9test. Apply official10second length filter after folds.",
        record_order="Sorted raw record IDs for reproducibility; original private paper record order/fold manifest unavailable",
        patient_ids_available=False,
        patient_disjointness_verified=False,
        preparation_function_sha256=sha(source),
        label_mapping_sha256=sha(mapping),
        seconds=time.time() - started,
    )
    write_json(root / "reports/data_preparation.json", info)
    write_json(
        root / "reports/input_lock.json",
        dict(
            files=files,
            source_hz=500,
            model_rates=[100, 250],
            n_records=len(records),
            n_labels=33,
        ),
    )
    print(
        json.dumps(
            {
                k: info[k]
                for k in [
                    "state",
                    "valid_waveforms",
                    "task_records",
                    "effective_positive_records",
                    "all_negative_records",
                    "splits",
                ]
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
