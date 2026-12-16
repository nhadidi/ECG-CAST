#!/usr/bin/env python3
"""Build the separate PTB-XL subclass and superclass targets on the frozen folds."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


from ecg_cast.data.benchmark_inputs import LOCKS


SHARED = ("signals.npy", "records.csv", "splits.npz", "validation_crops.npy", "test_crops.npy")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lock_files(task):
    return {Path(entry["relative_path"]).name: entry["sha256"] for entry in LOCKS[task]["files"]}


def prepare(data_root):
    source = data_root / "ptbxl250" / "processed"
    parent = lock_files("ptbxl")
    for name in ("classes.json", "diagnostic_mappings.json", "label_vocabulary.json", "targets.npy",
                 "records.csv", "splits.npz"):
        if sha(source / name) != parent[name]:
            raise ValueError(f"PTB-XL parent file differs from the fixed release pack at {name}")
    labels = json.loads((source / "classes.json").read_text())
    mapping = json.loads((source / "diagnostic_mappings.json").read_text())
    vocab = json.loads((source / "label_vocabulary.json").read_text())
    binary = np.load(source / "targets.npy", mmap_mode="r", allow_pickle=False)
    for scope in ("sub", "super"):
        kind = scope + "class"
        classes = vocab[f"label_diag_{kind}_filtered"]
        columns = [[index for index, code in enumerate(labels) if mapping[kind].get(code) == group]
                   for group in classes]
        targets = np.column_stack([binary[:, group].any(axis=1) for group in columns]).astype("<f4")
        final = data_root / f"ptbxl250_{scope}"
        if final.exists():
            raise FileExistsError(final)
        with TemporaryDirectory(prefix=f".ptbxl250_{scope}-", dir=data_root) as temporary:
            view = Path(temporary) / "view"
            prepared = view / "processed"
            prepared.mkdir(parents=True)
            for name in SHARED:
                path = (source / name).resolve(strict=True)
                if not path.is_relative_to(data_root):
                    raise ValueError("Keep the source PTB-XL pack and any symlink targets under --data-root")
                (prepared / name).symlink_to(path)
            (prepared / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
            np.save(prepared / "targets.npy", targets, allow_pickle=False)
            expected = lock_files(f"ptbxl_{scope}")
            for name in ("classes.json", "targets.npy"):
                if sha(prepared / name) != expected[name]:
                    raise ValueError(f"Reconstructed {scope} file differs from the archived {name}")
            view.rename(final)
        print(f"Prepared {scope} {targets.shape} at {final}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare(args.data_root.resolve(strict=True))


if __name__ == "__main__":
    main()
