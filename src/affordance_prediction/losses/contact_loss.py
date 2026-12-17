import torch
import torch.nn as nn

from .cross_entropy import CrossEntropyLoss
from .dice import DiceLoss
from .kl import KLLoss


class ContactLoss(nn.Module):
    """Weighted Contact2Grasp objective using the existing repository losses."""

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        kl_weight: float = 1e-3,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.kl_weight = kl_weight
        self.ce = CrossEntropyLoss()
        self.dice = DiceLoss()
        self.kl = KLLoss()

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mu_q: torch.Tensor,
        logvar_q: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if logits.shape != target.shape:
            raise ValueError(f"Shape mismatch: logits={logits.shape}, target={target.shape}")
        if logits.ndim == 2:
            logits = logits.unsqueeze(-1)
            target = target.unsqueeze(-1)
        if logits.ndim != 3 or logits.shape[-1] != 1:
            raise ValueError("Expected contact maps shaped (B, N) or (B, N, 1)")

        target = target.float()
        ce = self.ce(logits, target)
        dice = self.dice(logits.float().sigmoid(), target)
        kl = self.kl(mu_q, logvar_q, torch.zeros_like(mu_q), torch.zeros_like(logvar_q))
        reconstruction = self.ce_weight * ce + self.dice_weight * dice
        loss = reconstruction + self.kl_weight * kl

        return {
            "loss": loss,
            "reconstruction": reconstruction,
            "ce": ce,
            "dice": dice,
            "kl": kl,
        }
