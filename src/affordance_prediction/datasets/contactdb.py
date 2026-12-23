from pathlib import Path

import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset
from ..utils import furthest_point_indices, normalize_xyz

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
        Number of FPS-selected vertices, or None to return the full mesh.
    """
    def __init__(
        self,
        split: str,
        intent: str,
        data_root: str | Path = "data/ContactDB/contactmaps/contactdb_contactmaps",
        n_points: int | None = 2048,
    ):
        root = Path(data_root)
        if not root.is_dir():
            raise FileNotFoundError(root)
        if intent not in INTENTS:
            raise ValueError(f'Choose one from {INTENTS}')
        if split not in ("train", "val", "test"):
            raise ValueError('Choose one from ("train", "val", "test")')

        self.n_points = n_points
        self.anno = []
        self.obj = {}
        self.indices = {}
        self.object_paths = {}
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
                self.anno.append({
                    # just keep both shape_id and class so it have the same format with LASODataset
                    "shape_id": obj_name,
                    "class": obj_name,
                    "intent": grasp_intent,
                    "participant_id": int(par_id),
                    "path": str(path.resolve()),
                })
                self.object_paths.setdefault(obj_name, str(path.resolve()))
        if not self.anno:
            raise ValueError(f"No ContactDB maps for {split=} and {intent=} in {root.resolve()}")

        for shape_id in self.object_paths:
            vertices = self.get_original_xyz(shape_id)
            indices = np.arange(len(vertices)) if n_points is None else furthest_point_indices(vertices, n_points)
            self.indices[shape_id] = indices
            self.obj[shape_id] = normalize_xyz(torch.from_numpy(vertices[indices])).numpy()

    def get_original_xyz(self, shape_id: str) -> np.ndarray:
        """Load the original mesh vertices on demand."""
        mesh = trimesh.load(self.object_paths[shape_id], process=False)
        return np.asarray(mesh.vertices, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.anno)

    def __getitem__(self, index: int) -> dict:
        """
        Returns
        -------
        dict
            xyz: np.ndarray of shape (N, 3), centered and scaled to unit radius
            mask: np.ndarray of shape (N,), continuous contact scores for one participant
            valid_mask: np.ndarray of shape (N,), observed thermal measurements
        """
        anno = self.anno[index].copy()
        shape_id = anno["shape_id"]
        mesh = trimesh.load(anno["path"], process=False)
        intensity = np.asarray(mesh.visual.vertex_colors[:, 0], dtype=np.float32) / 255
        contact, valid = self._contact_scores(intensity)
        indices = self.indices[shape_id]

        anno.update({
            "xyz": self.obj[shape_id],
            "mask": contact[indices],
            "valid_mask": valid[indices],
        })
        return anno

    @staticmethod
    def _contact_scores(intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        intensity: np.ndarray
            discrete contact heat map, the original data. e.g: [0.0, 0.25, 0.5, 0.75, ...]

        Returns
        -------
        contact: np.ndarray
            continous contact heat map after applying sigmoid on the original data. e.g: [0.01, 0.123, 0.235, 0.0021, ...]
        valid: np.ndarray
            bool mask where intensity > 0. e.g: [False, True, True, True, ...]
        """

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
