from .laso import LASODataset, AFFORDANCE_TYPES
from .contactdb import ContactDBDataset

__all__ = [
    "AFFORDANCE_TYPES",
    "LASODataset",
    "ContactDBDataset",
    "build_dataset",
]

DATASET_REGISTRY = {
    "laso": LASODataset,
    "contactdb": ContactDBDataset,
}

def build_dataset(name: str, **kwargs):
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f'Unknown dataset: {name}. '
            f'Available datasets: {list(DATASET_REGISTRY)}'
        )
    if "root" in kwargs:
        if "data_root" in kwargs:
            raise ValueError("Specify only one of root and data_root")
        kwargs["data_root"] = kwargs.pop("root")
    if name == "contactdb":
        kwargs.pop("sampling_seed", None)  # Compatibility with older checkpoint configs.
        kwargs.pop("seed", None)
    return DATASET_REGISTRY[name](**kwargs)
