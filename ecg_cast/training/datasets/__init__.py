"""Release cohorts and ordered prediction export for 250 Hz downstream S4."""
from pathlib import Path

from .echo import EchoNextRecordings, read_subset
from .native import NativeRecordings


def benchmark_data(config, *, workspace=None):
    task = config["task"]
    if task != "echonext":
        return NativeRecordings(task, config["data_root"], workers=config.get("data_workers"))
    if config.get("subset_file") is None:
        return EchoNextRecordings(config["data_root"])
    if workspace is None:
        raise ValueError("An EchoNext subset requires its prepared workspace")
    selections, digest = read_subset(Path(workspace), config["subset_file"], config["subset_sha256"])
    return EchoNextRecordings(config["data_root"], classes=config["labels"],
                              selections=selections, subset_sha256=digest)


def save_predictions(path, data, split, targets, probabilities):
    """Save recording-order scores and identities for result analysis."""
    import numpy as np

    rows = data.split(split)
    if len(rows.ids) != len(targets) or len(rows.patients) != len(targets):
        raise ValueError("Prediction identities do not align to recording targets")
    temporary = path.with_name(f".{path.name}")
    np.savez_compressed(temporary, targets=targets, probabilities=probabilities,
                        patient_ids=rows.patients, record_ids=rows.ids, labels=np.asarray(data.classes))
    temporary.replace(path)
