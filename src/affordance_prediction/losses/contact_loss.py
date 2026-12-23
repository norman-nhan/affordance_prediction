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
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        target: torch.Tensor of shape (B, N, 1)
        valid_mask: torch.Tensor of shape (B, N, 1)
        """
        target = target.float()

        if valid_mask is not None:
            valid_mask = valid_mask.to(device=target.device, dtype=torch.bool)

        ce = self.ce(logits, target, valid_mask)
        dice = self.dice(logits.float().sigmoid(), target, valid_mask)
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
