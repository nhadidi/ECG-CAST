"""Binary classification losses and the Bernoulli R-Drop regularizer."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def classification_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    kind: str = "bce",
    reduction: str = "mean",
) -> torch.Tensor:
    """Binary cross-entropy on logits with explicit reduction."""
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have identical shapes")
    if reduction not in {"mean", "none"}:
        raise ValueError("reduction must be 'mean' or 'none'")
    if kind != "bce":
        raise ValueError("The published experiments use binary cross-entropy")
    return F.binary_cross_entropy_with_logits(logits, targets, reduction=reduction)


def symmetric_bernoulli_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exactly preserve the original mean of both Bernoulli KL directions.

    The factor 0.5, mean over batch AND label elements, temperature-squared
    scaling, and gradients through both dropout passes match the original
    PTB-XL and EchoNext R-Drop implementations.
    """
    if logits1.shape != logits2.shape:
        raise ValueError("both logits tensors must have identical shapes")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    za, zb = logits1 / temperature, logits2 / temperature
    return 0.5 * ((za.sigmoid() - zb.sigmoid()) * (za - zb)).mean() * temperature**2


def backward_supervised(model, inputs, targets, loss_kind, weight, use_rdrop, batch_examples):
    """Backpropagate one microbatch with the original example-weighted loss."""
    if use_rdrop:
        first, second = model(inputs), model(inputs)
        classification = .5 * (classification_loss(first, targets, kind=loss_kind) +
                               classification_loss(second, targets, kind=loss_kind))
        kl = symmetric_bernoulli_kl(first, second)
        loss = classification + weight * kl
    else:
        loss = classification_loss(model(inputs), targets, kind=loss_kind)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite supervised objective")
    (loss * (len(targets) / batch_examples)).backward()
    if use_rdrop:
        with torch.no_grad():
            bce = .5 * (torch.nn.functional.binary_cross_entropy_with_logits(first, targets) +
                        torch.nn.functional.binary_cross_entropy_with_logits(second, targets))
        return loss.item(), classification.item(), kl.item(), bce.item()
    value = loss.item()
    return value, value, 0., value
