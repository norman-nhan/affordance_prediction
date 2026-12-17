import torch
import torch.nn as nn

from ..modules import Pointnet2Encoder
from ..datasets.laso import AFFORDANCE_TYPES

class AffordanceNet(nn.Module):
    """Non-CVAE model"""
    def __init__(
        self,
        input_feature_dim: int = 0,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.model_kwargs = {
            "input_feature_dim": input_feature_dim,
            "dropout": dropout,
        }
        self.backbone = Pointnet2Encoder(input_feature_dim=input_feature_dim)

        # Independent affordance classifiers to predict grasp and wrap grasp separately
        self.classifiers = nn.ModuleDict({
            name: self._build_classifier(dropout)
            for name in AFFORDANCE_TYPES
        })

    @staticmethod
    def _build_classifier(dropout: float) -> nn.Module:
        return nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(128, 1, kernel_size=1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        points : torch.Tensor
            Input point cloud (B, N, 3 + C).

        Returns
        -------
        logits : torch.Tensor
            Point-wise affordance logits (B, N, A),
            where A is the number of affordance types.
        """
        local_feat, global_feat = self.backbone(points)

        # Each classifier produces (B, 1, N)
        logits = [
            classifier(local_feat).squeeze(1)
            for classifier in self.classifiers.values()
        ]

        # A tensors (B, N) -> (B, N, A)
        return torch.stack(logits, dim=-1)

    @torch.no_grad()
    def predict(self, points: torch.Tensor) -> torch.Tensor:
        return self.forward(points).sigmoid()
