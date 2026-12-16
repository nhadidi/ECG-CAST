"""Fit and evaluate the 250 Hz S4 arms on verified downstream cohorts."""
from __future__ import annotations

import argparse
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import signal
import time
import traceback

from ecg_cast.data.benchmark_inputs import LOCKS
from ecg_cast.data.verification import input_receipt_path, require_verified_inputs


def configure_runtime(gpu):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
        MKL_NUM_THREADS="4", NUMBA_NUM_THREADS="1",
    )


def verified_inputs(config, run, workspace, *, test=False):
    task = config["task"]
    if workspace is None:
        expected_root = Path(config["all_data_root"])
        manifest = run / config["input_manifest"]
        report_dir = run / "reports"
        separate_test = LOCKS[task]["separate_test_receipt"]
    else:
        expected_root = Path(config["data_root"]) / "raw"
        manifest = workspace / "manifests/expected_inputs.json"
        report_dir = workspace / "reports"
        separate_test = True
    receipt = input_receipt_path(report_dir, task, include_test=test and separate_test)
    proof = require_verified_inputs(receipt, task, include_test=test, manifest_path=manifest)
    if Path(proof["data_root"]).resolve() != expected_root.resolve():
        raise RuntimeError("Configuration and verified input roots disagree")
    return proof["pre_run_verification"]["receipt_sha256"]


def evaluate_recordings(model, data, split, batch_size):
    from .common import predict
    from .metrics import split_metrics

    targets, probabilities = predict(model, data, split, batch_size)
    metrics = split_metrics(targets, probabilities, data.classes)
    rhythm = getattr(data, "rhythm_classes", None)
    if rhythm is not None and len(rhythm):
        columns = data.rhythm_indices
        metrics["rhythm"] = split_metrics(targets[:, columns], probabilities[:, columns], rhythm)
    return metrics, targets, probabilities


def export_scores(output, data, split, scores, receipt):
    from .common import write_json
    from .datasets import save_predictions

    metrics, targets, probabilities = scores
    save_predictions(output / f"{split}_predictions.npz", data, split, targets, probabilities)
    write_json(output / f"{split}_metrics.json", {**receipt, **metrics})


def evaluate_checkpoint(config, checkpoint_path, output, split, *, workspace=None, run=None):
    """Score saved task weights with the same cohort and prediction path as fitting."""
    configure_runtime(config["gpu"])
    import torch
    from ecg_cast.models.s4 import create_model
    from .common import seed_all, sha
    from .datasets import benchmark_data

    verified_inputs(config, output if run is None else run, workspace, test=split == "test")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["config"]["task"] != config["task"]:
        raise ValueError("Checkpoint and evaluation task differ")
    seed_all(checkpoint["config"]["seed"])
    data = benchmark_data(config, workspace=workspace)
    if tuple(checkpoint["model"]["decoder.bias"].shape) != (len(data.classes),):
        raise ValueError("Checkpoint head width and prepared classes differ")
    checkpoint_labels = checkpoint.get("classes", checkpoint["config"].get("labels"))
    if checkpoint_labels is not None and list(checkpoint_labels) != list(data.classes):
        raise ValueError("Checkpoint and evaluation target order differ")
    model = create_model(len(data.classes), cache_dir=output / ".cache").cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    scores = evaluate_recordings(model, data, split, config["eval_batch_size"])
    receipt = {"checkpoint_epoch": checkpoint["epoch"], "checkpoint_sha256": sha(checkpoint_path),
               "split": split}
    if run is not None and split == "test":
        receipt.update(selected_epoch=checkpoint["epoch"], selection_uses_test=False)
    export_scores(output, data, split, scores, receipt)
    print(f"{split} macro AUROC {scores[0]['macro_auroc']:.8f}")
    return scores[0]


def train_epoch(config, model, data, optimizer, epoch, step, steps_per_epoch, limit, stopping,
                report_batch):
    import numpy as np
    import torch
    from .objectives import backward_supervised

    model.train()
    totals = np.zeros(5, dtype=np.float64)
    examples = 0
    batches = data.train_batches(config["seed"], epoch, config["batch_size"], config["micro_batch_size"])
    use_rdrop = bool(config["rdrop_weight"])
    for update, microbatches in enumerate(islice(batches, limit), 1):
        if stopping[0]:
            return None
        count = sum(len(targets) for _, targets in microbatches)
        weight = (config["rdrop_weight"] * min(1., (step + 1) / (config["rdrop_ramp_epochs"] * steps_per_epoch))
                  if use_rdrop else 0.0)
        optimizer.zero_grad(set_to_none=True)
        batch_sums = np.zeros(4, dtype=np.float64)
        for inputs, targets in microbatches:
            inputs, targets = inputs.cuda(non_blocking=True), targets.cuda(non_blocking=True)
            stats = backward_supervised(model, inputs, targets, config["classification_loss"],
                                        weight, use_rdrop, count)
            batch_sums += np.asarray(stats) * len(targets)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        totals[:4] += batch_sums
        totals[4] += float(norm) * count
        examples += count
        step += 1
        if update == 1 or update % 25 == 0:
            report_batch(update, step, weight, batch_sums / count)
    if stopping[0]:
        return None
    if examples != limit * config["batch_size"]:
        raise RuntimeError("Training did not yield the expected number of full batches")
    means = totals / examples
    return step, {
        "train_loss": float(means[0]), "train_classification": float(means[1]),
        "train_kl": float(means[2]), "train_bce_diagnostic": float(means[3]),
        "gradient_norm": float(means[4]), "rdrop_weight": weight, "updates": limit,
        "examples": examples, "crop_plan_sha256": data.last_train_plan_sha256,
    }


def checkpoint_epochs(run):
    saved = sorted((run / "epochs").glob("[0-9][0-9][0-9]/checkpoint.pt"))
    if [int(path.parent.name) for path in saved] != list(range(1, len(saved) + 1)):
        raise RuntimeError("Saved S4 checkpoint history has gaps")
    return saved


def point_to(checkpoint, path):
    if path.exists() and path.samefile(checkpoint):
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.hardlink_to(checkpoint)
    temporary.replace(path)


def train(config, run, *, resume=False, smoke=False, workspace=None):
    configure_runtime(config["gpu"])
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from ecg_cast.models.s4 import create_model
    from .common import (atomic_save, freeze_sources, model_hash, restore_rng, rng_state, seed_all,
                         sha, verify_sources, write_json)
    from .datasets import benchmark_data
    from .metrics import write_epoch_scalars, write_layout
    from .transfer import load_backbone

    if not torch.cuda.is_available():
        raise RuntimeError("S4 training requires CUDA")
    if resume and smoke:
        raise ValueError("Smoke runs use a fresh output directory")
    run.mkdir(parents=True, exist_ok=True)
    with (run / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = run / "config.json"
        if config_path.exists() != resume:
            raise ValueError("Use a new output directory or resume a run with the same code and settings")
        if resume and json.loads(config_path.read_text()) != config:
            raise ValueError("Resume configuration differs")
        train_digest = verified_inputs(config, run, workspace)
        test_digest = verified_inputs(config, run, workspace, test=True)
        source_hashes = freeze_sources()
        provenance = {"source_sha256": source_hashes, "input_receipt_sha256": train_digest,
                      "test_receipt_sha256": test_digest, "selection_uses_test": False, "smoke": smoke}
        provenance_path = run / "provenance.json"
        if resume and json.loads(provenance_path.read_text()) != provenance:
            raise RuntimeError("Resume requires the same code and input receipts")
        if not resume:
            write_json(provenance_path, provenance)
            write_json(config_path, config)

        started = time.monotonic()
        stopping = [False]

        def status(state, **details):
            write_json(run / "status.json", {
                "state": state, "pid": os.getpid(), "last_progress_unix": time.time(),
                "task": config["task"], "seed": config["seed"], "smoke": smoke, **details,
            })

        handlers = {sig: signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
                    for sig in (signal.SIGINT, signal.SIGTERM)}
        writer = None
        try:
            seed_all(config["seed"])
            status("loading_data")
            data = benchmark_data(config, workspace=workspace)
            classes = list(data.classes)
            if data.n_train < config["batch_size"]:
                raise ValueError("The cohort must supply at least one full training batch")
            steps_per_epoch = data.n_train // config["batch_size"]
            limit = min(2, steps_per_epoch) if smoke else steps_per_epoch
            final_epoch = 1 if smoke else config["epochs"]
            saved = checkpoint_epochs(run)
            if saved and not resume:
                raise RuntimeError("Fresh output directory contains S4 checkpoints")
            model = create_model(len(classes), cache_dir=run / ".cache").cuda()
            initial = config["initial_checkpoint"]
            transfer = (load_backbone(model, initial, downstream_outputs=(len(classes),))
                        if initial is not None and not saved else None)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                          weight_decay=config["weight_decay"])
            history = [json.loads(path.with_name("summary.json").read_text()) for path in saved]
            step, best_epoch, best = 0, 0, float("-inf")
            if saved:
                checkpoint = torch.load(saved[-1], map_location="cpu", weights_only=False)
                if checkpoint["config"] != config or checkpoint["classes"] != classes:
                    raise ValueError("Resume checkpoint and cohort differ")
                model.load_state_dict(checkpoint["model"], strict=True)
                optimizer.load_state_dict(checkpoint["optimizer"])
                restore_rng(checkpoint["rng"])
                step, best_epoch, best = checkpoint["step"], checkpoint["best_epoch"], checkpoint["best"]
            else:
                initialization = {
                    "sha256": model_hash(model), "parameters": sum(p.numel() for p in model.parameters()),
                    "seed": config["seed"], "pretrained": initial is not None, "transfer": transfer,
                    "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                    "sampler_backend": data.sampler_backend, "train_records": data.n_train,
                    "validation_records": data.n_val, "updates_per_epoch": steps_per_epoch,
                }
                initialization_path = run / "initialization.json"
                if initialization_path.exists() and json.loads(initialization_path.read_text()) != initialization:
                    raise RuntimeError("Restarted initialization differs")
                write_json(initialization_path, initialization)
            torch.cuda.reset_peak_memory_stats()
            completed = len(saved)
            writer = SummaryWriter(str(Path(config["tensorboard_root"]) / config["name"]),
                                   flush_secs=10, purge_step=step + 1 if resume else None)
            write_layout(writer, include_rhythm=bool(getattr(data, "rhythm_classes", None)))

            def report_batch(update, current_step, weight, stats):
                status("training", epoch=completed, current_epoch=epoch,
                       batch=update, steps=limit, rdrop_weight=weight, best_epoch=best_epoch)
                writer.add_scalar("live/classification", stats[1], current_step)
                writer.add_scalar("live/rdrop_kl", stats[2], current_step)

            for epoch in range(completed + 1, final_epoch + 1):
                verify_sources(source_hashes)
                tick = time.monotonic()
                trained = train_epoch(config, model, data, optimizer, epoch, step, steps_per_epoch,
                                      limit, stopping, report_batch)
                if trained is None:
                    status("stopped_by_user", epoch=completed, best_epoch=best_epoch)
                    return
                step, row = trained
                status("evaluating_validation", epoch=epoch, best_epoch=best_epoch)
                validation = evaluate_recordings(model, data, "val", config["eval_batch_size"])
                metrics = validation[0]
                score = metrics["macro_auroc"]
                improved = score > best
                if improved:
                    best_epoch, best = epoch, score
                row.update(epoch=epoch, validation_macro_auroc=score, validation_bce=metrics["recording_bce"],
                           validation_macro_auprc=metrics["macro_auprc"], best_epoch=best_epoch,
                           best_macro_auroc=best, learning_rate=config["learning_rate"],
                           seconds=time.monotonic() - tick,
                           peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
                folder = run / "epochs" / f"{epoch:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / "validation_metrics.json", {"epoch": epoch, "step": step, **metrics})
                write_json(folder / "summary.json", row)
                atomic_save(folder / "checkpoint.pt", {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "best_epoch": best_epoch,
                    "config": config, "classes": classes, "rng": rng_state(),
                })
                point_to(folder / "checkpoint.pt", run / "last.pt")
                if improved:
                    point_to(folder / "checkpoint.pt", run / "best.pt")
                    export_scores(run, data, "validation", validation, {"epoch": epoch})
                history.append(row)
                (run / "history.jsonl").write_text("".join(json.dumps(item) + "\n" for item in history))
                write_epoch_scalars(writer, step, metrics, None, row)
                writer.add_scalar("validation/best_macro_auroc", best, step)
                writer.flush()
                completed = epoch
                status("epoch_logged", epoch=epoch, best_epoch=best_epoch, best_macro_auroc=best)
                print(json.dumps({"event": "epoch", **row}), flush=True)

            if stopping[0]:
                status("stopped_by_user", epoch=completed, best_epoch=best_epoch)
                return
            status("evaluating_test", epoch=completed, best_epoch=best_epoch, best_macro_auroc=best)
            if verified_inputs(config, run, workspace, test=True) != test_digest:
                raise RuntimeError("Test receipt changed during fitting")
            selected = run / "epochs" / f"{best_epoch:03d}" / "checkpoint.pt"
            model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=False)["model"], strict=True)
            point_to(selected, run / "best.pt")
            optimizer.zero_grad(set_to_none=True)
            validation_path = run / "validation_metrics.json"
            if (not validation_path.is_file()
                    or json.loads(validation_path.read_text())["epoch"] != best_epoch
                    or not (run / "validation_predictions.npz").is_file()):
                validation = evaluate_recordings(model, data, "val", config["eval_batch_size"])
                export_scores(run, data, "validation", validation, {"epoch": best_epoch})
            write_json(run / "best_validation_metrics.json",
                       json.loads(selected.with_name("validation_metrics.json").read_text()))
            test = evaluate_recordings(model, data, "test", config["eval_batch_size"])
            export_scores(run, data, "test", test, {
                "selected_epoch": best_epoch, "selection_uses_test": False,
                "checkpoint_sha256": sha(selected),
            })
            write_epoch_scalars(writer, step, None, test[0], {})
            status("complete", epoch=completed, best_epoch=best_epoch, best_macro_auroc=best,
                   test_macro_auroc=test[0]["macro_auroc"], elapsed_seconds=time.monotonic() - started)
        except Exception as error:
            status("failed", error=repr(error), traceback=traceback.format_exc())
            raise
        finally:
            if writer is not None:
                writer.close()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    train(config, args.run_dir, resume=args.resume, smoke=args.smoke, workspace=args.workspace)


if __name__ == "__main__":
    main()
