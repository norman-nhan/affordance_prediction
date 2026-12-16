from pathlib import Path

import torch
import torch.nn as nn


def linear_stack(input_dim, hidden_dims, dropout=0.0):
    layers = []
    current_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(current_dim, hidden_dim), nn.ReLU(inplace=True)))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    return nn.Sequential(*layers), current_dim


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    return mu + torch.randn_like(std) * std


def validate_affordance_inputs(xyz, affordance=None):
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"Expected xyz [B, N, 3], got {tuple(xyz.shape)}")
    if affordance is None:
        return None
    if affordance.ndim == 3 and affordance.shape[-1] == 1:
        affordance = affordance.squeeze(-1)
    if affordance.ndim != 2 or affordance.shape != xyz.shape[:2]:
        raise ValueError(
            "Expected affordance [B, N] aligned with xyz, got "
            f"{tuple(affordance.shape)} for xyz {tuple(xyz.shape)}"
        )
    return affordance


def prepare_single_cloud(module, xyz, normalize=True):
    device = next(module.parameters()).device
    xyz_tensor = torch.as_tensor(xyz, dtype=torch.float32, device=device)
    if xyz_tensor.ndim == 2:
        xyz_tensor = xyz_tensor.unsqueeze(0)
    if xyz_tensor.ndim != 3 or xyz_tensor.shape[-1] != 3:
        raise ValueError(
            f"Expected xyz [N, 3] or [B, N, 3], got {tuple(xyz_tensor.shape)}"
        )
    if xyz_tensor.shape[0] != 1:
        raise ValueError("predict/sample accept one point cloud at a time")
    if normalize:
        xyz_tensor = xyz_tensor - xyz_tensor.mean(dim=1, keepdim=True)
        scale = torch.linalg.vector_norm(xyz_tensor, dim=-1).amax(
            dim=1, keepdim=True
        )
        xyz_tensor = xyz_tensor / scale.clamp_min(1e-8).unsqueeze(-1)
    return xyz_tensor


def load_checkpoint(model_class, checkpoint_path, device):
    checkpoint = torch.load(
        Path(checkpoint_path), map_location=device, weights_only=False
    )
    model_kwargs = checkpoint.get("model_kwargs")
    if model_kwargs is None:
        model_kwargs = checkpoint["config"]["model"]
    model = model_class(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model


class RepeatedFeatureDecoder(nn.Module):
    """Decode concatenated local, global, and latent features per point."""

    def __init__(self, local_dim, global_dim, latent_dim, hidden_dims, dropout):
        super().__init__()
        self.input_dim = local_dim + global_dim + latent_dim
        self.point_mlp, feature_dim = linear_stack(
            self.input_dim, hidden_dims, dropout=dropout
        )
        self.output = nn.Linear(feature_dim, 1)
        self.feature_dim = feature_dim

    def forward(self, local_features, global_features, latent):
        num_points = local_features.shape[1]
        repeated_global = global_features.unsqueeze(1).expand(-1, num_points, -1)
        repeated_latent = latent.unsqueeze(1).expand(-1, num_points, -1)
        decoder_input = torch.cat(
            (local_features, repeated_global, repeated_latent), dim=-1
        )
        decoder_features = self.point_mlp(decoder_input)
        return self.output(decoder_features), decoder_features
