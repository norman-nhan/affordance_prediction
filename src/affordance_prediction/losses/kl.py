import torch
import torch.nn as nn
from torch.distributions import Normal, kl_divergence


class KLLoss(nn.Module):
    """Batch-mean KL(q || p) for diagonal Gaussians, summed over latent dimensions."""

    def forward(
        self,
        mu_q: torch.Tensor,
        logvar_q: torch.Tensor,
        mu_p: torch.Tensor,
        logvar_p: torch.Tensor,
    ) -> torch.Tensor:
        posterior = Normal(mu_q, torch.exp(0.5 * logvar_q))
        prior = Normal(mu_p, torch.exp(0.5 * logvar_p))
        return kl_divergence(posterior, prior).sum(dim=-1).mean()


def gaussian_kl_divergence(mu_q, logvar_q, mu_p, logvar_p):
    """Compatibility function for callers of the original KL loss."""
    return KLLoss()(mu_q, logvar_q, mu_p, logvar_p)
