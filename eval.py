import argparse
import torch
from tqdm import tqdm

from affordance_prediction import build_model
from affordance_prediction.datasets import AFFORDANCE_TYPES, LASODataset
from affordance_prediction.metrics import AffordanceMetrics
from affordance_prediction.training.contact_cvae import evaluate_contact_metrics
from affordance_prediction.utils import rotate_xyz_batch, set_random_seed


@torch.no_grad()
def evaluate_affordance_metrics(
    model, dataset, device, batch_size, threshold, seed, *, random_rotation=False,
):
    model.eval()
    metrics = AffordanceMetrics(threshold)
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate affordance models under random rotations on LASO")
    parser.add_argument("ckpt")
    parser.add_argument("--data", "-d", help="data root")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-prior-samples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = state["config"]
    training = cfg["training"]
    device = torch.device(args.device)
    batch_size = args.batch_size if args.batch_size is not None else training["batch_size"]
    num_prior_samples = (
        args.num_prior_samples if args.num_prior_samples is not None
        else training.get("num_prior_samples", 16)
    )
    seed = args.seed if args.seed is not None else training["seed"]
    threshold = training["affordance_threshold"]
    if batch_size < 1 or num_prior_samples < 1:
        parser.error("batch size and number of prior samples must be positive")

    dataset = LASODataset(split=args.split, data_root=args.data or cfg["dataset"]["root"])
    set_random_seed(seed)
    model = build_model(name=cfg["model_name"], **state["model_kwargs"])
    model.load_state_dict(state["model"], strict=True)
    model.eval().to(device)

    print(f"Model: {cfg['model_name']} | split: {args.split} | annotations: {len(dataset)} | seed: {seed}")
    results = {}
    for name, random_rotation in (("Original", False), ("Rotated", True)):
        print(f"Evaluating {name.lower()} point clouds...", flush=True)
        if cfg["model_name"] == "contact_cvae":
            results[name] = evaluate_contact_metrics(
                model, dataset, device, batch_size, threshold, num_prior_samples, seed,
                random_rotation=random_rotation,
            )
        else:
            results[name] = evaluate_affordance_metrics(
                model, dataset, device, batch_size, threshold, seed,
                random_rotation=random_rotation,
            )

    print(f"{'Metric':<24} {'Original':>12} {'Rotated':>12} {'Change':>12}")
    for name, original in results["Original"].items():
        rotated = results["Rotated"][name]
        print(f"{name:<24} {original:12.6f} {rotated:12.6f} {rotated - original:+12.6f}")


if __name__ == "__main__":
    main()
