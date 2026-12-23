from pathlib import Path

import numpy as np
import trimesh
from torch.utils.data import Dataset

TEST_OBJECTS = ("mug", "pan", "wine_glass") # ContactDB CVPR 2019, Section 5.
VAL_OBJECTS = ("camera", "flashlight", "scissors")
EXCLUDED_OBJECTS = ("palm_print")
INTENTS = ("use", "handoff")

class ContactDBDataset(Dataset):
    """
    Parameters
    ----------
    split: str
        choose one in this tuple ["train", "val", "test"]
    intent: str
        choose one in this tuple ["use", "handoff"]
    data_root: str
        data root path. one level above all .ply files
    n_points: int | None
        Fixed vertex count for batching, or None to return the full mesh.
    """
    def __init__(
        self,
        split: str,
        intent: str,
        data_root: str | Path = "data/ContactDB/contactmaps/contactdb_contactmaps",
        n_points: int | None = None,
    ):
        root = Path(data_root)
        if not root.is_dir():
            raise FileNotFoundError(root)
        if intent not in INTENTS:
            raise ValueError(f'Choose one from {INTENTS}')
        if split not in ("train", "val", "test"):
            raise ValueError('Choose one from ("train", "val", "test")')

        self.n_points = n_points
        objects = {}
        for path in sorted(root.glob("full*/*.ply")):
            par_id, grasp_intent, obj_name = path.stem.split("_", 2)
            if not par_id.isdigit() or grasp_intent not in INTENTS:
                continue
            if obj_name in EXCLUDED_OBJECTS or grasp_intent != intent:
                # print(par_id, grasp_intent, obj_name)
                continue

            obj_split = "train"
            if obj_name in TEST_OBJECTS:
                obj_split = "test"
            elif obj_name in VAL_OBJECTS:
                obj_split = "val"
            
            if obj_split == split:
                anno = objects.setdefault(obj_name, {
                    "shape_id": obj_name,
                    "class": obj_name,
                    "intent": grasp_intent,
                    "participant_ids": [],
                    "paths": [],
                })
                anno["participant_ids"].append(int(par_id))
                anno["paths"].append(str(path.resolve()))
        self.anno = list(objects.values())
        if not self.anno:
            raise ValueError(f"No ContactDB maps for {split=} and {intent=} in {root.resolve()}")

    def __len__(self) -> int:
        return len(self.anno)

    def __getitem__(self, index: int) -> dict:
        """
        Returns
        -------
        dict
            xyz: np.ndarray of shape (N, 3)
            mask: np.ndarray of shape (M, N), continuous contact scores for M participants
            valid_mask: np.ndarray of shape (M, N), observed thermal measurements
        """
        anno = self.anno[index].copy()
        mesh = trimesh.load(anno["paths"][0], process=False)
        vertices = np.asarray(mesh.vertices)
        indices = slice(None) if self.n_points is None else np.random.choice(
            len(vertices), self.n_points, replace=True,
        )

        contacts, valid_masks = [], []
        for path in anno["paths"]:
            mesh = trimesh.load(path, process=False)
            intensity = np.asarray(mesh.visual.vertex_colors[:, 0], dtype=np.float32) / 255
            contact, valid = self._contact_scores(intensity)
            contacts.append(contact[indices])
            valid_masks.append(valid[indices])

        anno.update({
            "xyz": vertices[indices].astype(np.float32),
            "mask": np.stack(contacts),
            "valid_mask": np.stack(valid_masks),
        })
        return anno

    @staticmethod
    def _contact_scores(intensity):

        # Fit the sigmoid to observed intensities as in ContactDB Section 4.
        valid = intensity > 0
        contact = np.zeros_like(intensity) # continous number
        if valid.any():
            observed = intensity[valid]
            low, high = observed.min(), observed.max()
            if high == low:
                contact[valid] = 0.5
            else:
                scaled = (observed - low) / (high - low)
                contact[valid] = 1 / (1 + np.exp(-2 * np.log(19) * (scaled - 0.5)))

        return contact, valid

    @staticmethod
    def collate_fn(objects):
        """Keep the variable number of participant maps per object intact."""
        return objects
