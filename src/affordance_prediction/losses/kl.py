import torch


def gaussian_kl_divergence(mu_q, logvar_q, mu_p, logvar_p):
    """Batch-mean KL(q || p), summed over latent dimensions."""
    variance_ratio = torch.exp(logvar_q - logvar_p)
    mean_difference = (mu_q - mu_p).square() * torch.exp(-logvar_p)
    kl_per_dimension = 0.5 * (
        logvar_p - logvar_q + variance_ratio + mean_difference - 1.0
    )
    return kl_per_dimension.sum(dim=-1).mean()
