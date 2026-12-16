import torch
from tqdm import tqdm

from ..losses import AffordanceLoss, gaussian_kl_divergence


def run_cvae_epoch(
    model,
    loader,
    device,
    beta,
    threshold,
    optimizer=None,
    ce_weight=1.0,
    dice_weight=0.5,
    metrics_factory=None,
):
    """Shared epoch for standard, dual-encoder, and EMA CVAEs."""
    training = optimizer is not None
    model.train(training)
    criterion = AffordanceLoss(ce_weight=ce_weight, dice_weight=dice_weight)
    metrics = metrics_factory(threshold) if metrics_factory is not None else None
    totals = {
        "loss": 0.0,
        "reconstruction": 0.0,
        "bce": 0.0,
        "dice": 0.0,
        "kl": 0.0,
    }

    for batch in tqdm(loader, leave=False):
        points = batch["points"].to(device, non_blocking=True)
        targets = batch["affordance"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(
                points,
                affordance=targets,
                deterministic=not training,
                return_prior_prediction=True,
            )
            reconstruction = criterion(output["logits"], targets)
            kl = gaussian_kl_divergence(
                output["mu_q"], output["logvar_q"],
                output["mu_p"], output["logvar_p"],
            )
            loss = reconstruction["loss"] + beta * kl
            if training:
                loss.backward()
                optimizer.step()
                update_target = getattr(model, "update_target_encoder", None)
                if update_target is not None:
                    update_target()

        totals["loss"] += float(loss.detach())
        totals["reconstruction"] += float(reconstruction["loss"].detach())
        totals["bce"] += float(reconstruction["ce_loss"].detach())
        totals["dice"] += float(reconstruction["dice_loss"].detach())
        totals["kl"] += float(kl.detach())
        if metrics is not None:
            metrics.update(output["prior_logits"], targets, batch["shape_id"])

    batches = len(loader)
    if batches == 0:
        raise ValueError("Cannot run an epoch with an empty data loader")
    result = {name: value / batches for name, value in totals.items()}
    result["beta"] = beta
    if metrics is not None:
        result.update(metrics.compute())
    return result
