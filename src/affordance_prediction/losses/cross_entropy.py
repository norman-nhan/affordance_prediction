import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss from 3D AffordanceNet, Equation (2).
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : torch.Tensor
            Predicted logits (B, N, M).

        target : torch.Tensor
            Ground-truth affordance scores (B, N, M).

        Returns
        -------
        torch.Tensor
            Scalar cross-entropy loss.
        """
        loss = F.binary_cross_entropy_with_logits(
            logits,
            target,
            reduction="none",
        )

        # Average over points: (B, N, M) -> (B, M)
        loss = loss.mean(dim=1)

        # Sum over affordance categories: (B, M) -> (B,)
        loss = loss.sum(dim=-1)

        # Average over batch
        return loss.mean()