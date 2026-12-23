import argparse
import torch

from affordance_prediction import build_model
from affordance_prediction.datasets import build_dataset
from affordance_prediction.training.affordance_net import evaluate_affordance_metrics
from affordance_prediction.training.contact_cvae import evaluate_cvae_metrics
from affordance_prediction.utils import set_random_seed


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

    dataset_config = dict(cfg["dataset"])
    dataset_name = cfg.get("dataset_name", dataset_config.pop("name", "laso"))
    if args.data:
        dataset_config.pop("root", None)
        dataset_config["data_root"] = args.data
    if dataset_name == "contactdb":
        dataset_config.setdefault("n_points", 2048)
        dataset_config.setdefault("intent", "use")
    dataset = build_dataset(dataset_name, split=args.split, **dataset_config)
    set_random_seed(seed)
    model = build_model(name=cfg["model_name"], **state["model_kwargs"])
    model.load_state_dict(state["model"], strict=True)
    model.eval().to(device)

    print(f"Model: {cfg['model_name']} | split: {args.split} | annotations: {len(dataset)} | seed: {seed}")
    results = {}
    for name, random_rotation in (("Original", False), ("Rotated", True)):
        print(f"Evaluating {name.lower()} point clouds...", flush=True)
        if cfg["model_name"] == "contact_cvae":
            results[name] = evaluate_cvae_metrics(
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
