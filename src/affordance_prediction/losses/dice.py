import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Dice loss from 3D AffordanceNet, Equation (3).

    Considers both positive and negative affordance regions.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        probs: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        probs : torch.Tensor
            Predicted affordance scores (B, N, M).
            Values must be between 0 and 1.

        target : torch.Tensor
            Ground-truth affordance scores (B, N, M).

        Returns
        -------
        torch.Tensor
            Scalar Dice loss.
        """
        # Accumulate in float32 for numerical stability
        probs = probs.float()
        target = target.float()

        # Positive affordance regions
        pos_intersection = (target * probs).sum(dim=1)
        pos_union = (target + probs).sum(dim=1)

        pos_dice = (
            (pos_intersection + self.eps)
            / (pos_union + self.eps)
        )

        # Negative affordance regions
        neg_intersection = (
            (1 - target) * (1 - probs)
        ).sum(dim=1)

        neg_union = (
            2 - target - probs
        ).sum(dim=1)

        neg_dice = (
            (neg_intersection + self.eps)
            / (neg_union + self.eps)
        )

        # (B, M)
        # Same constant and reduction as the official 3D AffordanceNet loss.
        loss = 1.5 - pos_dice - neg_dice

        # Sum over affordance categories
        loss = loss.sum(dim=-1)

        # Average over batch
        return loss.mean()
