import torch
import torch.nn as nn

from .cross_entropy import CrossEntropyLoss
from .dice import DiceLoss


class AffordanceLoss(nn.Module):
    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.ce = CrossEntropyLoss()
        self.dice = DiceLoss(eps=eps)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        if logits.shape != target.shape:
            raise ValueError(
                f"Shape mismatch: "
                f"logits={logits.shape}, "
                f"target={target.shape}"
            )

        # Support both single-head and multi-head models
        if logits.ndim == 2:
            logits = logits.unsqueeze(-1)
            target = target.unsqueeze(-1)

        if logits.ndim != 3:
            raise ValueError(
                "Expected shape (B, N) or (B, N, M)"
            )

        target = target.float()

        probs = torch.sigmoid(logits.float())

        loss_ce = self.ce(logits, target)
        loss_dice = self.dice(probs, target)

        loss = (
            self.ce_weight * loss_ce
            + self.dice_weight * loss_dice
        )

        return {
            "loss": loss,
            "ce_loss": loss_ce,
            "dice_loss": loss_dice,
        }