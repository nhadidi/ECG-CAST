"""Bind the shared 250 Hz S4 recipe to a task and experiment arm."""
import json
from pathlib import Path

from ecg_cast.data.benchmark_inputs import LOCKS
from ecg_cast.paths import CONFIGS

RECIPE = json.loads((CONFIGS / "benchmarks/s4/recipe.json").read_text())
DATASETS = json.loads((CONFIGS / "benchmarks/data/cohorts.json").read_text())["datasets"]


def s4_recipe(task, arm, *, seed=None):
    if task not in DATASETS or arm not in RECIPE["arms"]:
        raise ValueError(f"Unknown S4 task or arm: {task}/{arm}")
    config = {**RECIPE["training"], **RECIPE["arms"][arm], "task": task, "arm": arm}
    if seed is not None:
        config["seed"] = seed
    config["name"] = f"{task}_{arm}_seed{config['seed']}"
    config["data_root"] = Path(DATASETS[task]["runtime_root"]).parts[0]
    config["input_manifest"] = LOCKS[task]["relative_manifest_path"]
    if config["initial_checkpoint"] is not None:
        config["initial_checkpoint"] = dict(config["initial_checkpoint"])
    return config
