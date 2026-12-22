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
        self.register_load_state_dict_pre_hook(self._migrate_legacy_state_dict)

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

    @staticmethod
    def _migrate_legacy_state_dict(
        module, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        """Move pre-Pointnet2Encoder checkpoint keys into the encoder wrapper."""
        legacy_prefixes = {
            "backbone.sa1.": "backbone.backbone.sa1.",
            "backbone.sa2.": "backbone.backbone.sa2.",
            "backbone.sa3.": "backbone.backbone.sa3.",
            "backbone.sa4.": "backbone.backbone.sa4.",
            "backbone.fp1.": "backbone.backbone.fp1.",
            "backbone.fp2.": "backbone.backbone.fp2.",
            "fp.": "backbone.fp.",
        }
        for key in list(state_dict):
            for old, new in legacy_prefixes.items():
                old_prefix = prefix + old
                if key.startswith(old_prefix):
                    new_key = prefix + new + key[len(old_prefix):]
                    if new_key in state_dict:
                        error_msgs.append(
                            f"Conflicting checkpoint keys: {key!r} and {new_key!r}"
                        )
                    else:
                        state_dict[new_key] = state_dict.pop(key)
                    break
