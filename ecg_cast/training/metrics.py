"""Recording-level metrics and TensorBoard logging."""
import numpy as np

from .common import recording_metrics


MACRO_TAGS = {
    "macro_auroc": "macro_auroc",
    "macro_auprc": "macro_auprc",
    "recording_bce": "bce",
}

TRAINING_TAGS = {
    "train_loss": "train/total_loss",
    "train_classification": "train/classification",
    "train_bce_diagnostic": "train/bce_diagnostic",
    "train_kl": "train/rdrop_kl",
    "rdrop_weight": "train/rdrop_weight",
    "gradient_norm": "train/gradient_norm",
    "learning_rate": "train/learning_rate",
    "seconds": "runtime/epoch_seconds",
    "peak_allocated_mib": "runtime/peak_allocated_mib",
}


def split_metrics(targets, probabilities, classes):
    metrics = recording_metrics(targets, probabilities, classes)
    y = np.asarray(targets)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
    per_label_bce = -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(axis=0)
    for label, bce in zip(metrics["per_label"], per_label_bce):
        label["bce"] = float(bce)
    return metrics


def write_epoch_scalars(writer, epoch, validation, test, training):
    for split, group, auroc_tag, metrics in (
        ("validation", "labels", "validation_auroc", validation),
        ("test", "test labels", "auroc", test),
    ):
        if metrics is None:
            continue
        for key, tag in MACRO_TAGS.items():
            writer.add_scalar(f"{split}/{tag}", metrics[key], epoch)
            if "rhythm" in metrics:
                writer.add_scalar(f"{split}/{tag}_rhythm", metrics["rhythm"][key], epoch)
        for label in metrics["per_label"]:
            name = str(label["label"]).replace("/", "_")
            prefix = f"{group}/{name}"
            writer.add_scalar(f"{prefix}/{auroc_tag}", label["auroc"], epoch)
            bce_tag = "validation_bce" if split == "validation" else "bce"
            writer.add_scalar(f"{prefix}/{bce_tag}", label["bce"], epoch)
            writer.add_scalar(f"{prefix}/mean_probability", label["mean_probability"], epoch)
    for key, tag in TRAINING_TAGS.items():
        if key in training:
            writer.add_scalar(tag, training[key], epoch)


def write_layout(writer, *, include_rhythm=False):
    charts = {"Macro AUROC": "macro_auroc", "Macro AUPRC": "macro_auprc", "BCE": "bce"}
    if include_rhythm:
        charts.update({"Rhythm macro AUROC": "macro_auroc_rhythm", "Rhythm macro AUPRC": "macro_auprc_rhythm"})
    writer.add_custom_scalars({
        "Validation and test": {
            title: ["Multiline", [f"validation/{tag}", f"test/{tag}"]]
            for title, tag in charts.items()
        },
    })
