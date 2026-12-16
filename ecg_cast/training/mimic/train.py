"""Four-GPU supervised MIMIC-IV-ECG pretraining with a global batch of 64."""
from datetime import timedelta
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import time
import traceback

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "4")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from .distributed_data import DistributedData
from ..common import freeze_sources, model_hash, seed_all, sha, verify_sources, write_json
from ecg_cast.models.s4 import create_model, use_linear_projection
from .scoring import commit, label_metadata, log_metrics, scores, validate_inputs
from .training_step import paired_losses

class PairedForward(torch.nn.Module):
    """Give DDP one graph containing both dropout passes."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, inputs):
        return self.backbone(inputs), self.backbone(inputs)


def status(run, state, **details):
    write_json(run / "status.json", {"state": state, "pid": os.getpid(),
                                     "updated_unix": time.time(), **details})


def snapshot_rng(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)


def masked_update(model, optimizer, crops, targets, observed_indices, global_count, weight, world):
    optimizer.zero_grad(set_to_none=True)
    first, second = model(crops)
    bce, kl = paired_losses(first, second, targets)
    bce_sum = bce.flatten().index_select(0, observed_indices).sum()
    kl_sum = kl.flatten().index_select(0, observed_indices).sum()
    # DDP divides summed gradients by world size. Normalize by the global
    # number of observed entries, which can differ across rank-local batches.
    total = bce_sum + weight * kl_sum
    (total * (world / global_count)).backward()
    torch.nn.utils.get_total_norm(
        [p.grad for p in model.parameters() if p.grad is not None], error_if_nonfinite=True
    )
    optimizer.step()
    return torch.stack((total.detach(), bce_sum.detach(), kl_sum.detach()))


def train_epoch(model, optimizer, data, epoch, steps, device, stopping, writer, run, config):
    model.train()
    total = torch.zeros(3, dtype=torch.float64, device=device)
    n_observed = 0
    start_step = (epoch - 1) * steps
    world = config["world_size"]
    batches = data.training_batches(config["seed"], epoch, config["global_batch_size"])
    count = 0
    for count, (crops, targets, observed) in enumerate(batches, 1):
        step = start_step + count
        weight = config["rdrop_weight"] * min(1.0, step / (config["rdrop_ramp_epochs"] * steps))
        global_count = int(data.global_observed_counts[count - 1])
        if global_count <= 0:
            raise RuntimeError("The global batch has no observed labels")
        indices = observed.flatten().nonzero().flatten()
        local = masked_update(model, optimizer, crops.to(device), targets.to(device),
                              indices.to(device), global_count, weight, world)
        total.add_(local)
        n_observed += global_count
        if count == 1 or count % 25 == 0:
            flags = torch.cat((local, torch.tensor([stopping[0]], device=device)))
            dist.all_reduce(flags)
            loss, bce, kl, stop_count = flags.tolist()
            if stop_count:
                return None
            if writer is not None:
                status(run, "training", completed_epochs=epoch - 1, epoch=epoch, batch=count,
                       steps=steps, global_crops_per_update=config["global_batch_size"])
                writer.add_scalar("live/classification_bce", bce / global_count, step)
                writer.add_scalar("live/rdrop_kl", kl / global_count, step)
                print(json.dumps({"epoch": epoch, "batch": count, "steps": steps,
                                  "loss": loss / global_count}), flush=True)
    if count != steps:
        raise RuntimeError("The sharded loader did not deliver the full epoch")
    summed = torch.cat((total, torch.tensor([stopping[0]], dtype=torch.float64, device=device)))
    dist.all_reduce(summed)
    loss, bce, kl, stop_count = summed.tolist()
    if stop_count:
        return None
    return {"total_loss": loss / n_observed, "classification_bce": bce / n_observed,
            "rdrop_kl": kl / n_observed, "observed_targets": n_observed,
            "crop_plan_sha256": data.crop_plan_sha256, "learning_rate": config["learning_rate"]}


def fingerprints(run, inputs):
    validate_inputs(run, Path(inputs["labels"]), Path(inputs["packed"]), Path(inputs["archive_receipt"]))
    manifest_path = run / "reports/data_manifest.json"
    expected = {"config_sha256": sha(run / "config.json"), "prepared_data_sha256": sha(manifest_path)}
    provenance = run / "provenance.json"
    if provenance.is_file():
        previous = json.loads(provenance.read_text())
        if any(previous[name] != digest for name, digest in expected.items()):
            raise RuntimeError("Configuration or verified inputs differ from the checkpointed run")
        verify_sources(previous["source_sha256"])
    else:
        previous = {**expected, "source_sha256": freeze_sources(), "selection_uses_test": False,
                    "initialization": "from_scratch"}
        write_json(provenance, previous)
    return previous["source_sha256"]


def checkpoint_history(path):
    names = sorted(directory for directory in path.iterdir() if directory.name.isdecimal())
    if [int(directory.name) for directory in names] != list(range(1, len(names) + 1)):
        raise RuntimeError("Checkpoint history has gaps")
    return names


def run_training(rank, world, device, stopping, run, config, inputs):
    lead = rank == 0
    epochs = run / "epochs"
    labels = Path(inputs["labels"])
    packed = Path(inputs["packed"])
    if lead:
        status(run, "validating_inputs", world_size=world)
        (run / "reports").mkdir(exist_ok=True)
        epochs.mkdir(exist_ok=True)
        source_hashes = fingerprints(run, inputs)
    dist.barrier(device_ids=[device.index])
    saved = checkpoint_history(epochs)
    preparation, classes = label_metadata(labels)
    seed_all(config["seed"])

    # Rank 0 creates the CUDA header facade before other ranks read it.
    if lead:
        backbone = create_model(len(classes), cache_dir=run / ".cache").to(device)
    dist.barrier(device_ids=[device.index])
    if not lead:
        backbone = create_model(len(classes), cache_dir=run / ".cache").to(device)
    use_linear_projection(backbone)
    model = DistributedDataParallel(PairedForward(backbone), device_ids=[device.index],
                                   broadcast_buffers=False, gradient_as_bucket_view=True)
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    data = DistributedData(labels, packed, workers=config["data_workers_per_rank"],
                           rank=rank, world=world)
    split_counts = {name: len(rows) for name, rows in data.splits.items()}
    if (data.classes != classes or split_counts != {"train": 709587, "validation": 40271, "test": 39101}
            or split_counts != {name: info["records"] for name, info in preparation["full"].items()}):
        raise RuntimeError("Unexpected MIMIC training cohort or vocabulary")
    steps = len(data.splits["train"]) // config["global_batch_size"]
    if saved:
        checkpoint = torch.load(saved[-1] / "checkpoint.pt", map_location="cpu", weights_only=False)
        if (checkpoint["config"] != config or checkpoint["epoch"] != len(saved)
                or checkpoint["step"] != steps * len(saved) or checkpoint["classes"] != data.classes
                or len(checkpoint["rng_by_rank"]) != world):
            raise RuntimeError("Checkpoint does not match the DDP plan")
        backbone.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(checkpoint["rng_by_rank"][rank], device)
    else:
        torch.cuda.manual_seed(config["seed"] + rank)
        if lead:
            write_json(run / "initialization.json", {
                "model_hash": model_hash(backbone), "seed": config["seed"],
                "cuda_dropout_seeds": [config["seed"] + i for i in range(world)],
                "classes": data.classes, "pretrained": False, "label_version": preparation["label_version"],
            })

    history = []
    writer = None
    if lead:
        write_json(run / "dataset.json", {
            "splits": split_counts, "label_version": preparation["label_version"],
            "labels": len(data.classes), "world_size": world,
            "global_batch_size": config["global_batch_size"], "rank_batch_size": config["global_batch_size"] // world,
            "updates_per_epoch": steps, "examples_per_epoch": steps * config["global_batch_size"],
        })
        writer = SummaryWriter(str(run / "tensorboard"), purge_step=0 if saved else None)
        writer.add_text("experiment/config", json.dumps(config, indent=2), 0)
        for directory in saved:
            row = json.loads((directory / "summary.json").read_text())
            history.append(row)
            log_metrics(writer, "validation", json.loads((directory / "validation_metrics.json").read_text()), row["epoch"])

    try:
        for epoch in range(len(saved) + 1, config["epochs"] + 1):
            if lead:
                verify_sources(source_hashes)
            tick = time.monotonic()
            torch.cuda.reset_peak_memory_stats(device)
            train = train_epoch(model, optimizer, data, epoch, steps, device, stopping, writer, run, config)
            if train is None:
                if lead:
                    status(run, "stopped_by_user", completed_epochs=epoch - 1)
                return
            if lead:
                status(run, "evaluating_validation", epoch=epoch, completed_epochs=epoch - 1)
            values = data.predict_all(backbone, "validation", config["eval_batch_size_per_rank"])
            rngs = [None] * world if lead else None
            dist.gather_object(snapshot_rng(device), rngs, dst=0)
            if lead:
                metrics = scores(*values, data.classes)
                if metrics["defined_macro_auroc"] is None:
                    raise RuntimeError("No validation targets have both positive and negative labels")
                summary = {"epoch": epoch, **train, "seconds": time.monotonic() - tick,
                           "validation_macro_auroc": metrics["macro_auroc"],
                           "validation_defined_macro_auroc": metrics["defined_macro_auroc"],
                           "validation_macro_auprc": metrics["macro_auprc"],
                           "validation_bce": metrics["recording_bce"],
                           "rank0_peak_mib": torch.cuda.max_memory_allocated(device) / 2**20}
                commit(epochs / f"{epoch:03d}",
                       {"epoch": epoch, "step": epoch * steps, "config": config,
                        "model": backbone.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng_by_rank": rngs, "classes": data.classes}, summary, metrics)
                log_metrics(writer, "validation", metrics, epoch)
                for key in ("total_loss", "classification_bce", "rdrop_kl", "learning_rate"):
                    writer.add_scalar(f"train/{key}", train[key], epoch)
                writer.flush()
                history.append(summary)
                status(run, "epoch_saved", completed_epochs=epoch, validation_macro_auroc=metrics["macro_auroc"],
                       validation_defined_macro_auroc=metrics["defined_macro_auroc"])
                print(json.dumps(summary), flush=True)
            stop = torch.tensor([stopping[0]], dtype=torch.int32, device=device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                if lead:
                    status(run, "stopped_by_user", completed_epochs=epoch)
                return
        best_epoch = torch.zeros(1, dtype=torch.int64, device=device)
        if lead:
            best_epoch[0] = max(history, key=lambda row: row["validation_defined_macro_auroc"])["epoch"]
            status(run, "evaluating_test", completed_epochs=config["epochs"], best_epoch=int(best_epoch.item()))
        dist.broadcast(best_epoch, src=0)
        epoch = int(best_epoch.item())
        selected = epochs / f"{epoch:03d}" / "checkpoint.pt"
        chosen = torch.load(selected, map_location="cpu", weights_only=False)
        backbone.load_state_dict(chosen["model"], strict=True)
        values = data.predict_all(backbone, "test", config["eval_batch_size_per_rank"])
        if lead:
            metrics = scores(*values, data.classes)
            write_json(run / "test_metrics.json", {"epoch": epoch, "checkpoint_sha256": sha(selected),
                                                   "selection_uses_test": False,
                                                   "checkpoint_selection": "validation_defined_macro_auroc",
                                                   **metrics})
            log_metrics(writer, "test", metrics, epoch)
            status(run, "complete", completed_epochs=config["epochs"], best_epoch=epoch,
                   test_macro_auroc=metrics["macro_auroc"], test_defined_macro_auroc=metrics["defined_macro_auroc"])
        dist.barrier(device_ids=[device.index])
    finally:
        if writer is not None:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    run = parser.parse_args().run_dir.resolve(strict=True)
    binding = json.loads((run / "config.json").read_text())
    config, inputs = binding["recipe"], binding["inputs"]
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != config["world_size"] or world != 4 or local != rank:
        raise RuntimeError("Launch with four ranks on a single host")
    if config["global_batch_size"] % world or torch.cuda.device_count() != world:
        raise RuntimeError("Expected four GPU devices and an evenly divided global batch")
    stopping = [False]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
    lock = None
    if rank == 0:
        lock = (run / "training.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    backend = os.environ.get("MIMIC_DIST_BACKEND", "nccl")
    options = {"device_id": device} if backend == "nccl" else {}
    dist.init_process_group(backend, timeout=timedelta(minutes=10), **options)
    try:
        run_training(rank, world, device, stopping, run, config, inputs)
    except Exception as error:
        print(f"rank {rank}: {error!r}", flush=True)
        if rank == 0:
            status(run, "failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
