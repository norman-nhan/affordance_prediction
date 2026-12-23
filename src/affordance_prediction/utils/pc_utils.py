import torch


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
