"""Entry points for the paper's 250 Hz S4 and MIMIC training."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from ecg_cast.paths import CONFIGS, ROOT
from .recipe import s4_recipe


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_model_recipe(config):
    settings = {"model_hz": 250, "s4_layers": 4, "crop_seconds": 2.5, "precision": "float32"}
    if any(config.get(key) != value for key, value in settings.items()):
        raise ValueError("Expected the published four-layer 250 Hz FP32 S4 with 2.5 s crops")


def plan_recipe(path, seed=None):
    recipe = read_json(path)
    return s4_recipe(recipe["task"], recipe["arm"], seed=seed)


def downstream_config(config, data_root, run, gpu, seed=None, initial_checkpoint=None, *, evaluation=False):
    descriptor = read_json(config)
    if "arm" in descriptor:
        cfg = s4_recipe(descriptor["task"], descriptor["arm"], seed=seed)
    elif evaluation:
        validate_model_recipe(descriptor)
        cfg = s4_recipe(descriptor["task"], "bce")
    else:
        raise ValueError("Use a paper S4 task/arm configuration")
    validate_model_recipe(cfg)
    data_root = Path(data_root).resolve(strict=True)
    task_data = (data_root / cfg["data_root"]).resolve(strict=True)
    cfg.update(data_root=str(task_data), all_data_root=str(data_root),
               tensorboard_root=str(run / "tensorboard"), gpu=str(gpu))
    if evaluation:
        return cfg
    initial = cfg["initial_checkpoint"]
    if initial is None:
        if initial_checkpoint is not None:
            raise ValueError("Scratch training requires random initialization")
    else:
        checkpoint = Path(initial_checkpoint or ROOT / initial["path"]).resolve(strict=True)
        if sha256(checkpoint) != initial["sha256"]:
            raise ValueError("The MIMIC initialization checkpoint hash differs")
        initial["path"] = str(checkpoint)
    return cfg


def run_downstream(args):
    run = args.run_dir.resolve()
    cfg = downstream_config(args.config, args.data_root, run, args.gpu, args.seed,
                            args.initial_checkpoint)
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    from ecg_cast.data.benchmark_inputs import bind_inputs
    from .downstream import train

    if (run / "config.json").exists() != args.resume:
        raise ValueError("Use a new --run-dir for training or --resume for an existing run")
    if args.resume and read_json(run / "config.json") != cfg:
        raise ValueError("Resume configuration differs from the saved configuration")
    bind_inputs(cfg["task"], cfg["all_data_root"], run)
    train(cfg, run, resume=args.resume, smoke=args.smoke)


def run_pretraining(args):
    run = args.run_dir.resolve()
    recipe = read_json(args.config)
    validate_model_recipe(recipe)
    inputs = {name: str(getattr(args, name).resolve(strict=True))
              for name in ("labels", "packed", "archive_receipt")}
    binding = {"recipe": recipe, "inputs": inputs}
    if args.dry_run:
        print(json.dumps(binding, indent=2))
        return
    run.mkdir(parents=True, exist_ok=True)
    bound_config = run / "config.json"
    if bound_config.exists():
        if read_json(bound_config) != binding:
            raise ValueError("Pretraining workspace is bound to a different configuration or input")
    else:
        with bound_config.open("x") as stream:
            json.dump(binding, stream, indent=2, allow_nan=False)
            stream.write("\n")
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc-per-node=4", "--module", "ecg_cast.training.mimic.train",
                    "--run-dir", str(run)], check=True)


def run_evaluation(args):
    output = args.output.resolve()
    cfg = downstream_config(args.config, args.data_root, output, args.gpu, evaluation=True)
    from ecg_cast.data.benchmark_inputs import bind_inputs
    from .downstream import evaluate_checkpoint

    bind_inputs(cfg["task"], cfg["all_data_root"], output)
    evaluate_checkpoint(cfg, args.checkpoint.resolve(strict=True), output, args.split)


def downstream_seed(value):
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be a nonnegative 32-bit integer")
    return seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="python -m ecg_cast")
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="Train a 250 Hz S4 benchmark")
    train.add_argument("model", choices=("s4",))
    train.add_argument("--run-dir", type=Path, required=True)
    train.add_argument("--initial-checkpoint", type=Path)
    train.add_argument("--seed", type=downstream_seed)
    train.add_argument("--dry-run", action="store_true")
    run_mode = train.add_mutually_exclusive_group()
    run_mode.add_argument("--resume", action="store_true")
    run_mode.add_argument("--smoke", action="store_true",
                          help="Exercise up to two training batches, validation, selection, and test export")
    train.set_defaults(run=run_downstream)
    plan = actions.add_parser("plan", help="Display a committed 250 Hz S4 recipe")
    plan.add_argument("model", choices=("s4",), nargs="?", default="s4")
    plan.add_argument("--config", type=Path, required=True)
    plan.set_defaults(run=lambda args: print(json.dumps(plan_recipe(args.config), indent=2)))
    pretrain = actions.add_parser("pretrain", help="Run the four-GPU ECG-CAST pretraining recipe")
    pretrain.add_argument("--config", type=Path, default=CONFIGS / "pretraining/ecg-cast.json")
    pretrain.add_argument("--run-dir", type=Path, required=True)
    pretrain.add_argument("--labels", type=Path, required=True)
    pretrain.add_argument("--packed", type=Path, required=True)
    pretrain.add_argument("--archive-receipt", type=Path, required=True)
    pretrain.add_argument("--dry-run", action="store_true")
    pretrain.set_defaults(run=run_pretraining)
    evaluate = actions.add_parser("evaluate", help="Evaluate a saved S4 checkpoint")
    evaluate.add_argument("model", choices=("s4",))
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="test")
    evaluate.set_defaults(run=run_evaluation)
    for command in (train, evaluate):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--gpu", default="0")
    args = parser.parse_args(argv)
    args.run(args)
