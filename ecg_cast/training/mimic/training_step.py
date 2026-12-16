"""Batch-64 FP32 R-Drop update with fixed-size CUDA indexing."""

from ..objectives import classification_loss


def paired_losses(a, b, target):
    bce = 0.5 * (classification_loss(a, target, reduction="none")
                 + classification_loss(b, target, reduction="none"))
    kl = 0.5 * (a.sigmoid() - b.sigmoid()) * (a - b)
    return bce, kl
