"""Prepare MIMIC-IV-ECG labels and waveform shards for pretraining."""

import argparse
import fcntl
from pathlib import Path

from .cohort import build_labels
from .pack import pack_dataset
from .release import extract_release


def prepare_dataset(archive, output):
    from .waveform_qc import write_quality_table

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare-mimic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = extract_release(archive, output)
        quality = output / "waveform_qc.csv.gz"
        write_quality_table(raw, quality)
        labels = output / "labels"
        build_labels(raw, quality, labels)
        pack_dataset(labels, archive, output / "archive_verified.json", output / "packed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Downloaded MIMIC-IV-ECG v1.0 ZIP")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the prepared cohort and shards")
    args = parser.parse_args(argv)
    prepare_dataset(args.archive.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
