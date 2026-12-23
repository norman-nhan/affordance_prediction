import torch
import torch.nn as nn

from ..modules import MLPDecoder, PosteriorMLP, Pointnet2Encoder

class ContactCVAE(nn.Module):
    """PointNet++ adaptation of the Contact2Grasp contact-map CVAE."""

    def __init__(
        self,
        input_feature_dim: int = 0,
        latent_dim: int = 64,
        local_dim: int = 128,
        global_dim: int = 128,
        sa1_radius: float = 0.04,
    ):
        super().__init__()
        if local_dim != 128 or global_dim != 128:
            raise ValueError("Pointnet2Encoder requires local_dim=global_dim=128")

        self.model_kwargs = {
            "input_feature_dim": input_feature_dim,
            "latent_dim": latent_dim,
            "sa1_radius": sa1_radius
        }
        self.input_feature_dim = input_feature_dim
        self.latent_dim = latent_dim

        # Used in both training and inference
        self.condition_encoder = Pointnet2Encoder(input_feature_dim=input_feature_dim, sa1_radius=sa1_radius)
        self.decoder = MLPDecoder(
            latent_dim=latent_dim,
            local_dim=local_dim,
            global_dim=global_dim,
        )

        # Training-only posterior path (not executed during inference)
        self.posterior_encoder = Pointnet2Encoder(input_feature_dim=input_feature_dim + 1, sa1_radius=sa1_radius)
        self.posterior_mlp = PosteriorMLP(input_dim=global_dim, latent_dim=latent_dim)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False
    ) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def sample_prior_z(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        deterministic: bool = False,
    ) -> torch.Tensor:
        z = torch.zeros(batch_size, self.latent_dim, device=device, dtype=dtype)
        if not deterministic:
            z = torch.randn_like(z)
        return z

    def forward(
        self,
        points: torch.Tensor,
        affordance: torch.Tensor | None = None,
        deterministic: bool = False,
        return_prior_prediction: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run training reconstruction (with affordance) or inference (without affordance)."""
        if points.ndim != 3 or points.shape[-1] != 3 + self.input_feature_dim:
            raise ValueError(
                f"Expected points shaped (B, N, {3 + self.input_feature_dim}), "
                f"got {tuple(points.shape)}"
            )

        # ── Inference mode (no affordance provided) ──
        if affordance is None:
            return {"logits": self.predict_logits(points, deterministic=deterministic)}

        # ── Training mode (affordance provided) ──
        if affordance.shape not in (points.shape[:2], (*points.shape[:2], 1)):
            raise ValueError("Expected affordance shape (B, N) or (B, N, 1)")

        squeeze_last = affordance.ndim == 2
        aff = affordance.unsqueeze(-1) if squeeze_last else affordance

        # Posterior branch -> latent z
        posterior_points = torch.cat((points, aff.to(points)), dim=-1)
        _, posterior_global = self.posterior_encoder(posterior_points)
        mu_q, logvar_q = self.posterior_mlp(posterior_global)
        z_q = self.reparameterize(mu_q, logvar_q, deterministic=deterministic)

        # Condition branch + decoder -> logits
        local_feat, global_feat = self.condition_encoder(points)
        logits = self.decoder(local_feat, global_feat, z_q)

        result: dict[str, torch.Tensor] = {
            "logits": logits.squeeze(-1) if squeeze_last else logits,
            "mu_q": mu_q,
            "logvar_q": logvar_q,
            "mu_p": torch.zeros_like(mu_q),
            "logvar_p": torch.zeros_like(logvar_q),
        }

        if return_prior_prediction:
            z_p = self.sample_prior_z(
                batch_size=points.shape[0],
                device=points.device,
                dtype=points.dtype,
                deterministic=deterministic,
            )
            with torch.no_grad():
                prior_logits = self.decoder(local_feat, global_feat, z_p)
            result["prior_logits"] = (
                prior_logits.squeeze(-1) if squeeze_last else prior_logits
            )

        return result

    @torch.no_grad()
    def sample_logits(
        self,
        points: torch.Tensor,
        num_samples: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate prior logits (B, K, N, 1), reusing object features."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        local_feat, global_feat = self.condition_encoder(points)
        samples = []
        for _ in range(num_samples):
            z = torch.randn(
                points.shape[0], self.latent_dim,
                device=points.device, dtype=points.dtype, generator=generator,
            )
            samples.append(self.decoder(local_feat, global_feat, z))
        return torch.stack(samples, dim=1)

    @torch.no_grad()
    def predict_logits(
        self, points: torch.Tensor, deterministic: bool = False
    ) -> torch.Tensor:
        """Inference: sample z ~ N(0, I) and decode logits (B, N, 1)."""
        z = self.sample_prior_z(
            batch_size=points.shape[0],
            device=points.device,
            dtype=points.dtype,
            deterministic=deterministic,
        )
        local_feat, global_feat = self.condition_encoder(points)
        return self.decoder(local_feat, global_feat, z)

    @torch.no_grad()
    def predict(
        self, points: torch.Tensor, deterministic: bool = False
    ) -> torch.Tensor:
        """Inference: return contact probabilities in [0, 1] with shape (B, N, 1)."""
        return self.predict_logits(points, deterministic=deterministic).sigmoid()
