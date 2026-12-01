"""Segmentation losses for the lightweight training pipeline."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits, targets, eps=1.0):
    """Per-image soft Dice loss (works with binary masks in [0, 1])."""
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dims)
    denom = probs.sum(dims) + targets.sum(dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """BCE + soft Dice; empirically more stable than BCE alone for thin structures."""

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        dice = soft_dice_loss(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice


def build_loss(name: str):
    name = (name or "bce").lower()
    if name in ("bce", "bce_only"):
        return nn.BCEWithLogitsLoss()
    if name in ("bce_dice", "dice_bce", "bce+dice"):
        return BCEDiceLoss()
    raise ValueError(f"Unknown loss '{name}'")
