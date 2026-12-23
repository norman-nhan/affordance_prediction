import argparse
import logging
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from ..datasets import AFFORDANCE_TYPES, ContactDBDataset, build_dataset
from ..losses import ContactLoss
from ..metrics import ContactDBMetrics, LASOMetrics
from ..models import ContactCVAE
from ..utils import make_loader, rotate_xyz_batch, set_random_seed

@torch.no_grad()
def evaluate_cvae_metrics(
    model, dataset, device, batch_size, threshold, num_prior_samples, seed,
    *, random_rotation=False,
):
    """Evaluate a fixed model using all annotations of each distinct shape."""
    model.eval()
    contactdb = isinstance(dataset, ContactDBDataset)
    metrics = ContactDBMetrics(threshold, eval_cvae=True) if contactdb else LASOMetrics(threshold, eval_cvae=True)
    groups = {}
    for index, annotation in enumerate(dataset.anno):
        groups.setdefault(annotation["shape_id"], []).append(index)

    generator = torch.Generator(device=device).manual_seed(seed)
    rotation_generator = torch.Generator(device=device).manual_seed(seed)
    shape_groups = list(groups.values())

    for start in tqdm(range(0, len(shape_groups), batch_size), desc="Contact metrics", leave=False):
        batch_groups = shape_groups[start:start + batch_size]
        references = [[dataset[index] for index in group] for group in batch_groups]
        points = torch.stack([
            torch.as_tensor(group[0]["xyz"], dtype=torch.float32) for group in references
        ]).to(device)
        if random_rotation:
            axis = torch.randint(0, 3, (len(points),), device=device, generator=rotation_generator)
            deg = torch.rand(len(points), device=device, generator=rotation_generator) * 360
            points = rotate_xyz_batch(points, axis, deg)
        predictions = model.sample_logits(points, num_prior_samples, generator).cpu()
        for logits, group in zip(predictions, references):
            targets = torch.stack([
                torch.as_tensor(anno["mask"], dtype=torch.float32) for anno in group
            ])
            if contactdb:
                valid = torch.stack([torch.as_tensor(anno["valid_mask"]) for anno in group])
                metrics.update(logits.squeeze(-1), targets, valid)
            else:
                affordance_indices = torch.tensor([
                    AFFORDANCE_TYPES.index(anno["affordance"]) for anno in group
                ])
                metrics.update(logits.squeeze(-1), targets, affordance_indices)
    return metrics.compute()


def run_cvae_epoch(
    model, loader, criterion, device, threshold=0.5, optimizer=None,
    *, num_prior_samples=16, seed=0, random_rotation=False,
):
    """Optimize posterior reconstruction and measure prior contact predictions."""
    training = optimizer is not None
    model.train(training)
    contactdb = isinstance(loader.dataset, ContactDBDataset)
    metrics = None
    if training:
        metrics = ContactDBMetrics(threshold, eval_cvae=False) if contactdb else LASOMetrics(threshold)
    totals = dict.fromkeys(("loss", "reconstruction", "ce", "dice", "kl"), 0.0)
    samples = 0

    for batch in tqdm(loader, leave=False):
        points = batch["xyz"].to(device, dtype=torch.float32, non_blocking=True)
        targets = batch["mask"].to(device, dtype=torch.float32, non_blocking=True)
        valid = batch.get("valid_mask")
        if valid is not None:
            valid = valid.to(device, non_blocking=True)
        if training and random_rotation:
            axis = torch.randint(0, 3, (len(points),), device=device)
            deg = torch.rand(len(points), device=device) * 360
            points = rotate_xyz_batch(points, axis, deg)
        with torch.set_grad_enabled(training):
            output = model(
                points,
                affordance=targets,
                deterministic=not training,
                return_prior_prediction=training,
            )
            losses = criterion(
                output["logits"], targets, output["mu_q"], output["logvar_q"], valid_mask=valid
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                optimizer.step()

        batch_size = points.shape[0]
        samples += batch_size
        for name in totals:
            totals[name] += float(losses[name].detach()) * batch_size
        if training:
            if contactdb:
                for logits, target, observed in zip(output["prior_logits"], targets, valid):
                    metrics.update(logits.unsqueeze(0), target.unsqueeze(0), observed.unsqueeze(0))
            else:
                affordance_indices = torch.tensor([
                    AFFORDANCE_TYPES.index(name) for name in batch["affordance"]
                ])
                metrics.update(output["prior_logits"], targets, affordance_indices)

    if samples == 0:
        raise ValueError("Cannot run an epoch with an empty data loader")
    result = {name: value / samples for name, value in totals.items()}
    if training:
        result.update(metrics.compute())
    else:
        result.update(evaluate_cvae_metrics(
            model, loader.dataset, device, loader.batch_size, threshold, num_prior_samples, seed
        ))
    return result


def main():
    parser = argparse.ArgumentParser(description="Train ContactCVAE on LASO or ContactDB")
    parser.add_argument("config", help="Optional YAML configuration path")
    parser.add_argument("--resume", type=Path, help="Checkpoint to resume training from")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    training_config = config["training"]
    set_random_seed(training_config["seed"])
    random_rotation = training_config.get("random_rotation", False)
    logging.info("Random rotation augmentation: %s", random_rotation)
    device = torch.device(training_config.get("device", "cuda"))
    dataset_config = dict(config["dataset"])
    dataset_name = config.get("dataset_name", dataset_config.pop("name", "laso"))
    if dataset_name == "contactdb":
        dataset_config.setdefault("n_points", 2048)
        dataset_config.setdefault("intent", "use")
    datasets = {
        split: build_dataset(dataset_name, split=split, **dataset_config)
        for split in ("train", "val", "test")
    }
    loaders = {
        split: make_loader(dataset, training_config, shuffle=split == "train")
        for split, dataset in datasets.items()
    }
    logging.info("Dataset samples: %s", ", ".join(
        f"{split}={len(dataset)}" for split, dataset in datasets.items()
    ))

    model = ContactCVAE(**config["model"]).to(device)
    criterion = ContactLoss(
        ce_weight=float(training_config.get("ce_weight", 0.5)),
        dice_weight=float(training_config.get("dice_weight", 0.5)),
        kl_weight=float(training_config.get("kl_weight", 1e-3)),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["lr"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    total_epochs = int(training_config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=float(training_config["min_lr"])
    )
    threshold = float(training_config["affordance_threshold"])
    num_prior_samples = int(training_config.get("num_prior_samples", 16))
    if num_prior_samples < 1:
        raise ValueError("num_prior_samples must be positive")
    seed = int(training_config["seed"])
    run_dir = Path(training_config["run_root"])
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    start_epoch = 1

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_iou = float(checkpoint["best_val_iou"])
        start_epoch = int(checkpoint["epoch"]) + 1
        logging.info("Resuming from %s at epoch %d/%d", args.resume, start_epoch, total_epochs)

    with SummaryWriter(
        run_dir / "tensorboard", purge_step=start_epoch if args.resume else None
    ) as writer, logging_redirect_tqdm():
        for epoch in range(start_epoch, total_epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_metrics = run_cvae_epoch(
                model, loaders["train"], criterion, device, threshold, optimizer,
                random_rotation=random_rotation,
            )
            val_metrics = run_cvae_epoch(
                model, loaders["val"], criterion, device, threshold,
                num_prior_samples=num_prior_samples, seed=seed,
            )
            scheduler.step()
            logging.info(
                "Epoch %03d/%03d | lr %.2e | train loss %.4f | val loss %.4f | "
                "val MSE %.4f AUC %.4f mAP %.4f aIoU %.4f | GED %.4f pairwise IoU %.4f diversity %.4f",
                epoch, total_epochs, current_lr, train_metrics["loss"], val_metrics["loss"],
                val_metrics["mse"], val_metrics["auc"], val_metrics["map"], val_metrics["aiou"],
                val_metrics["ged"], val_metrics["avg_pairwise_iou"], val_metrics["sample_diversity"],
            )
            for split, values in (("train", train_metrics), ("val", val_metrics)):
                for name, value in values.items():
                    writer.add_scalar(f"{split}/{name}", value, epoch)
            writer.add_scalar("train/lr", current_lr, epoch)

            is_best = val_metrics["mean_iou"] > best_iou
            best_iou = max(best_iou, val_metrics["mean_iou"])
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "model_kwargs": model.model_kwargs,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_iou": best_iou,
                "current_iou": val_metrics["mean_iou"],
                "config": config,
            }
            torch.save(checkpoint, checkpoint_dir / "last.pt")
            if is_best:
                torch.save(checkpoint, checkpoint_dir / "best.pt")
            if epoch % 5 == 0:
                torch.save(checkpoint, checkpoint_dir / f"epoch_{epoch}.pt")

        best = torch.load(checkpoint_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        test_metrics = run_cvae_epoch(
            model, loaders["test"], criterion, device, threshold,
            num_prior_samples=num_prior_samples, seed=seed,
        )
        for name, value in test_metrics.items():
            writer.add_scalar(f"test/{name}", value, best["epoch"])
        logging.info("Test metrics (best validation epoch %d): %s", best["epoch"], test_metrics)


if __name__ == "__main__":
    main()
