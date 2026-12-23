import torch
import torch.nn as nn

from pointnet2.pointnet2_modules import PointnetFPModule
from .backbone import Pointnet2Backbone

class Pointnet2Encoder(nn.Module):
    def __init__(self, input_feature_dim: int=0, sa1_radius: float=0.04):
        super().__init__()
        self.backbone = Pointnet2Backbone(
            input_feature_dim=input_feature_dim,
            sa1_radius=sa1_radius,
        )

        # Propagate features to original input points
        self.fp = PointnetFPModule(
            mlp=[256 + input_feature_dim, 256, 128]
        )
    
    def forward(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features, xyz, end_points = self.backbone(points)

        # (B, 256, 1024) -> (B, 128, N)
        local_feat = self.fp(
            end_points["input_xyz"],
            xyz,
            end_points["input_features"],
            features,
        )
        global_feat = local_feat.amax(dim=-1) # (B, 128, N) -> (B, 128,)
        return local_feat, global_feat