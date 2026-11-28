"""Marching-cubes surfaces, voxel-to-physical coordinates, and triangle areas."""
from __future__ import annotations

import numpy as np
from skimage.measure import marching_cubes
from molar_select import largest_cc
CANAL = 5

def surf(mask, sp_zyx):
    """Marching-cubes surface vertices (mm, (z, y, x)) and faces."""
    if mask.sum() < 10:
        return (None, None)
    idx = np.argwhere(mask)
    lo, hi = (idx.min(0), idx.max(0) + 1)
    sub = np.pad(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32), 1)
    try:
        v, f, *_ = marching_cubes(sub, level=0.5, spacing=sp_zyx)
    except (ValueError, RuntimeError):
        return (None, None)
    return (v + (lo - 1) * np.array(sp_zyx), f)

def phys(idx_zyx, img):
    """Voxel indices (z, y, x) to physical LPS coordinates (x, y, z)."""
    D = np.array(img.GetDirection()).reshape(3, 3)
    o = np.array(img.GetOrigin())
    sp = np.array(img.GetSpacing())
    ijk = idx_zyx[:, ::-1].astype(float)
    return o + ijk * sp @ D.T

def v_edge(f, v):
    a = v[f[:, 1]] - v[f[:, 0]]
    b = v[f[:, 2]] - v[f[:, 0]]
    return (0.5 * np.linalg.norm(np.cross(a, b), axis=1), None)
