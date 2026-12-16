import numpy as np
import torch
from torch.utils.data import Dataset


class CVAELASODataset(Dataset):
    """Single-affordance LASO samples used by all three CVAE variants."""

    def __init__(self, samples, num_points):
        self.samples = samples
        self.num_points = num_points

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with np.load(sample["path"], allow_pickle=False) as data:
            points = data["points"].astype(np.float32)
            affordance = data[sample["affordance_key"]].astype(np.float32)

        if len(points) != self.num_points:
            raise ValueError(
                f"{sample['path']} has {len(points)} points; expected {self.num_points}"
            )
        if points.shape[0] != affordance.shape[0]:
            raise ValueError(
                f"Point/affordance length mismatch in {sample['path']}: "
                f"{points.shape[0]} versus {affordance.shape[0]}"
            )

        return {
            "points": torch.from_numpy(points),
            "affordance": torch.from_numpy(affordance),
            "shape_id": sample["shape_id"],
            "object_class": sample["object_class"],
            "affordance_type": sample.get(
                "affordance_type", sample["affordance_key"]
            ),
            "path": str(sample["path"]),
        }
