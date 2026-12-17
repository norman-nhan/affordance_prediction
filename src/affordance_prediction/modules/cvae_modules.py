import torch
import torch.nn as nn


class PosteriorMLP(nn.Module):
    """Map pooled global point-and-contact features to diagonal Gaussian (mu, logvar)."""

    def __init__(self, input_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2 * latent_dim),
        )

    def forward(self, global_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.mlp(global_feat).chunk(2, dim=-1)
        return mu, logvar.clamp(min=-20.0, max=20.0)


class MLPDecoder(nn.Module):
    """Predict per-point contact logits from local, global, and latent z features."""

    def __init__(
        self,
        latent_dim: int = 64,
        local_dim: int = 128,
        global_dim: int = 128,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(local_dim + global_dim + latent_dim, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 1, kernel_size=1),
        )

    def forward(
        self,
        local_features: torch.Tensor,
        global_features: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        num_points = local_features.shape[-1]
        global_expanded = global_features.unsqueeze(-1).expand(-1, -1, num_points)
        z_expanded = z.unsqueeze(-1).expand(-1, -1, num_points)
        features = torch.cat((local_features, global_expanded, z_expanded), dim=1)
        return self.mlp(features).transpose(1, 2).contiguous()