import argparse
from pathlib import Path
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
import logging

from ..datasets import AFFORDANCE_TYPES, build_dataset
from ..losses import AffordanceLoss
from ..metrics import LASOMetrics
from ..models import AffordanceNet
from ..utils import make_loader, rotate_xyz_batch, set_random_seed


@torch.no_grad()
def evaluate_affordance_metrics(
    model, dataset, device, batch_size, threshold, seed, *, random_rotation=False,
):
    model.eval()
    metrics = LASOMetrics(threshold)
    groups = {}
    for index, annotation in enumerate(dataset.anno):
        groups.setdefault(annotation["shape_id"], []).append(index)

    generator = torch.Generator(device=device).manual_seed(seed)
    shape_groups = list(groups.values())
    for start in tqdm(range(0, len(shape_groups), batch_size), desc="Affordance metrics", leave=False):
        references = [
            [dataset[index] for index in group]
            for group in shape_groups[start:start + batch_size]
        ]
        points = torch.stack([
            torch.as_tensor(group[0]["xyz"], dtype=torch.float32) for group in references
        ]).to(device)
        if random_rotation:
            axis = torch.randint(0, 3, (len(points),), device=device, generator=generator)
            deg = torch.rand(len(points), device=device, generator=generator) * 360
            points = rotate_xyz_batch(points, axis, deg)

        predictions = model(points).cpu()  # (B, N, A)
        for logits, group in zip(predictions, references):
            targets = torch.stack([
                torch.as_tensor(anno["mask"], dtype=torch.float32) for anno in group
            ])
            head_indices = torch.tensor([
                AFFORDANCE_TYPES.index(anno["affordance"]) for anno in group
            ])
            selected_logits = logits.T[head_indices]  # (M, N)
            metrics.update(selected_logits, targets, head_indices)
    return metrics.compute()


def run_epoch(model, loader, criterion, device, threshold: float=0.5, optimizer=None, *, random_rotation=False, seed=0):
    """
    Run epoch
    
    Parameters
    ----------
    threshold: float
        affordance threshold. less than threshold is 0, more than threshold is 1.
    """
    
    training = optimizer is not None
    model.train(training)
    metrics = LASOMetrics(threshold) if training else None
    totals = {"loss": 0.0, "ce_loss": 0.0, "dice_loss": 0.0}

    for batch in tqdm(loader, leave=False):
        points = batch["xyz"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)
        if training and random_rotation:
            axis = torch.randint(0, 3, (len(points),), device=device)
            deg = torch.rand(len(points), device=device) * 360
            points = rotate_xyz_batch(points, axis, deg)
        head_indices = torch.tensor(
            [AFFORDANCE_TYPES.index(name) for name in batch["affordance"]],
            device=device,
        )
        with torch.set_grad_enabled(training):
            logits = model(points)
            selected_logits = logits.gather(
                2, head_indices[:, None, None].expand(-1, logits.shape[1], 1)
            ).squeeze(-1)
            losses = criterion(selected_logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                optimizer.step()

        for name in totals:
            totals[name] += float(losses[name].detach())
        if training:
            metrics.update(selected_logits.detach(), targets, head_indices)

    batches = max(len(loader), 1)
    result = {name: value / batches for name, value in totals.items()}
    if training:
        result.update(metrics.compute())
    else:
        result.update(evaluate_affordance_metrics(
            model, loader.dataset, device, loader.batch_size, threshold, seed,
        ))
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("config", help="config path", default="data/LASO_dataset")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    
    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    training_config = config["training"]
    set_random_seed(training_config["seed"])
    random_rotation = training_config.get("random_rotation", False)
    logging.info("Random rotation augmentation: %s", random_rotation)
    device = torch.device(training_config.get("device", "cuda"))

    dataset_config = dict(config["dataset"])
    dataset_name = config.get("dataset_name", dataset_config.pop("name", "laso"))
    if dataset_name != "laso":
        raise ValueError("AffordanceNet training requires LASO affordance annotations")
    datasets = {
        split: build_dataset(dataset_name, split=split, **dataset_config)
        for split in ("train", "val", "test")
    }
    loaders = {
        split: make_loader(dataset, training_config, shuffle=split == "train")
        for split, dataset in datasets.items()
    }
    logging.info(
        "Official LASO shapes: "
        + ", ".join(f"{split}={len(dataset)}" for split, dataset in datasets.items())
    )

    model = AffordanceNet(**config["model"]).to(device)
    criterion = AffordanceLoss(
        ce_weight=training_config.get("ce_weight", 1.0),
        dice_weight=training_config.get("dice_weight", 1.0),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config.get("lr", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-6)),
    )
    total_epochs = training_config["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(total_epochs),
        eta_min=float(training_config.get("min_lr", 1e-5)),
    )

    run_dir = Path(training_config["run_root"])
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(run_dir / "tensorboard")
    best_iou = -1.0
    aff_threshold = training_config.get("affordance_threshold", 0.5)
    with logging_redirect_tqdm():
        for epoch in range(1, training_config["epochs"] + 1):
            train_metrics = run_epoch(
                model, loaders["train"], criterion, device,
                threshold=aff_threshold, optimizer=optimizer,
                random_rotation=random_rotation,
            )
            val_metrics = run_epoch(
                model, loaders["val"], criterion, device,
                threshold=aff_threshold, seed=training_config["seed"],
            )
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]
            logging.info(
                f"Epoch {epoch:03d}/{total_epochs:03d} | lr {current_lr:.2e} | "
                f"train loss {train_metrics['loss']:.4f} | "
                f"val loss {val_metrics['loss']:.4f} | "
                f"val MSE {val_metrics['mse']:.4f} "
                f"AUC {val_metrics['auc']:.4f} "
                f"mAP {val_metrics['map']:.4f} "
                f"aIoU {val_metrics['aiou']:.4f}"
            )
            for split, values in (("train", train_metrics), ("val", val_metrics)):
                for name, value in values.items():
                    writer.add_scalar(f"{split}/{name}", value, epoch)
            writer.add_scalar("train/lr", current_lr, epoch)
            is_best =  val_metrics["mean_iou"] > best_iou
            if is_best:
                best_iou = val_metrics["mean_iou"]
                

            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "model_kwargs": model.model_kwargs,
                "optimizer": optimizer.state_dict(),
                "best_val_iou": max(best_iou, val_metrics["mean_iou"]),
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
    test_metrics = run_epoch(
        model, loaders["test"], criterion, device, aff_threshold, seed=training_config["seed"],
    )
    for name, value in test_metrics.items():
        writer.add_scalar(f"test/{name}", value, best["epoch"])
    writer.close()
    print(f"Test metrics (best validation epoch {best['epoch']}): {test_metrics}")

if __name__ == "__main__":
    main()
