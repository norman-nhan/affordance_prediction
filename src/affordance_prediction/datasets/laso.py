import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from ..utils.data_utils import load_pkl_by_split
AFFORDANCE_TYPES = ("grasp", "wrap_grasp")

class LASODataset(Dataset):
    def __init__(
        self,
        split: str,
        data_root: str | Path = "data/LASO_dataset",
    ):
        self.anno = []
        anno_list, self.obj = load_pkl_by_split(data_root=data_root, split=split)
        for anno in anno_list:
            if anno["affordance"] not in AFFORDANCE_TYPES:
                continue
            else:
                self.anno.append(anno)
        
    def __len__(self) -> int:
        return len(self.anno)

    def __getitem__(self, index: int) -> dict:
        anno = self.anno[index].copy()
        shape_id = anno["shape_id"]
        xyz = self.obj[shape_id]
        anno.update({"xyz": xyz})
        return anno

    def find_obj_by_class(self, obj_class:str)-> list[dict]:
        return [
            self[i] for i, anno in enumerate(self.anno) if anno["class"] == obj_class
        ]

    def find_obj_by_aff(self, aff:str) -> list[dict]:
        return [
            self[i] for i, anno in enumerate(self.anno) if anno["affordance"] == aff
        ]


    def find_obj_have_both_aff(self) -> list[dict]:
            df = pd.DataFrame(self.anno)
            counts = df.groupby("shape_id")["affordance"].nunique()
            eligible_ids = set(counts[counts >= len(AFFORDANCE_TYPES)].index)
            return [self[i] for i, anno in enumerate(self.anno) if anno["shape_id"] in eligible_ids]