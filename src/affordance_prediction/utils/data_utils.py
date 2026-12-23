from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader

def load_npz(path:str) -> tuple[np.ndarray, np.ndarray]:
    """Load npz file and return xyz, surface normal, and affordance ground truth
    
    Returns
    -------
    xyz: np.ndarray
        xyz (N, 3)
    aff: np.ndarray
        affordance score ground truth
    """
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    xyz = data["points"].astype(np.float32)
    aff = data["affordance"].astype(np.float32)
    return xyz, aff

def load_pkl_by_split(data_root, split) -> tuple[list[dict], dict[str, np.ndarray]]:
    """
    Load data based on split
    
    Returns
    -------
    anno: list
        List of item, each item contains these keys: ['shape_id', 'class', 'affordance', 'mask'].
        - shape_id: unique id for each shape
        - class: object class
        - affordance: affordance type
        - mask: affordance score. np.ndarray of shape (2048,)
    obj: dict
        {shape_id: xyz}. xyz is np.ndarray of shape (2048, 3)
    """
    anno_path = Path(f"{data_root}/anno_{split}.pkl")
    obj_path = Path(f"{data_root}/objects_{split}.pkl")
    if not anno_path.is_file():
        raise FileNotFoundError(anno_path.resolve())
    if not obj_path.is_file():
        raise FileNotFoundError(obj_path.resolve())

    anno = np.load(anno_path, allow_pickle=True)
    obj = np.load(obj_path, allow_pickle=True)
    return anno, obj        


def make_loader(dataset, training_config: dict, shuffle: bool, collate_fn=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=training_config.get("batch_size", 4),
        shuffle=shuffle,
        num_workers=training_config.get("workers", 8),
        pin_memory=training_config.get("pin_memory", True),
        collate_fn=collate_fn,
    )
