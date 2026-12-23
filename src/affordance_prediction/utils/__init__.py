import random
import numpy as np
import torch
from .data_utils import load_pkl_by_split, make_loader
from .pc_utils import normalize_xyz, rotate_xyz_batch, furthest_point_indices

__all__ = [
    "load_pkl_by_split",
    "make_loader",
    "normalize_xyz",
    "rotate_xyz_batch",
    "furthest_point_indices"
]

def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
