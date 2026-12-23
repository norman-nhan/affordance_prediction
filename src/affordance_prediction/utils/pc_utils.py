import numpy as np
import torch


def furthest_point_indices(xyz: np.ndarray, n_points: int) -> np.ndarray:
    """Select vertex indices with deterministic farthest point sampling on CPU."""
    if not 0 < n_points <= len(xyz):
        raise ValueError("n_points must be between 1 and the number of vertices")
    indices = np.empty(n_points, dtype=np.int64)
    distances = np.full(len(xyz), np.inf, dtype=np.float32)
    farthest = 0
    for i in range(n_points):
        indices[i] = farthest
        delta = xyz - xyz[farthest]
        squared = np.einsum("ij,ij->i", delta, delta)
        np.minimum(distances, squared, out=distances)
        distances[farthest] = -1
        farthest = distances.argmax()
    return indices


def normalize_xyz(xyz: torch.Tensor) -> torch.Tensor:
    """Center each cloud and scale its furthest point to unit distance."""
    centered = xyz - xyz.mean(dim=-2, keepdim=True)
    scale = centered.norm(dim=-1, keepdim=True).amax(dim=-2, keepdim=True)
    return centered / scale.clamp_min(torch.finfo(xyz.dtype).eps)


def rotate_xyz_batch(xyz, axis, deg):
    """Rotate each point cloud around its specified axis.

    Parameters
    ----------
    xyz: torch.Tensor (B, N, 3)
    axis: torch.Tensor (B,)
        0: rotate around x
        1: rotate around y
        2: rotate around z
    deg: torch.Tensor (B,)
        Rotation angle in degrees.

    Returns
    -------
    torch.Tensor (B, N, 3)
    """
    axis = axis.to(device=xyz.device, dtype=torch.long)
    rad = torch.deg2rad(deg.to(xyz))
    c = torch.cos(rad)
    s = torch.sin(rad)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)

    Rx = torch.stack([
        o, z, z,
        z, c, -s,
        z, s, c,
    ], dim=-1).reshape(-1, 3, 3)

    Ry = torch.stack([
        c, z, s,
        z, o, z,
        -s, z, c,
    ], dim=-1).reshape(-1, 3, 3)

    Rz = torch.stack([
        c, -s, z,
        s, c, z,
        z, z, o,
    ], dim=-1).reshape(-1, 3, 3)

    rotations = torch.stack([Rx, Ry, Rz], dim=1)  # (B, 3, 3, 3)
    R = rotations[torch.arange(xyz.shape[0], device=xyz.device), axis]

    return torch.bmm(xyz, R.transpose(1, 2))
