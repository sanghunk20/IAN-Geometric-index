"""Voxel membership of points sampled along the canal centerline."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from align_stage3 import phys_to_arraycoord

def lookup(mask, points):
    points = np.asarray(points, int)
    valid = ((points >= 0) & (points < np.array(mask.shape))).all(axis=1)
    v = np.zeros(len(points), bool)
    v[valid] = mask[tuple(points[valid].T)]
    return v

def signed_membership(mask, img, points):
    """Nearest voxel membership plus interpolated signed EDT (not exact STL distance)."""
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, mask.shape)
    sub = mask[tuple((slice(a, b) for a, b in zip(lo, hi)))]
    sp = np.asarray(img.GetSpacing())[::-1]
    sdf = ndimage.distance_transform_edt(~sub, sampling=sp) - ndimage.distance_transform_edt(sub, sampling=sp)
    coord = phys_to_arraycoord(points, img)
    nearest = lookup(mask, np.floor(coord + 0.5).astype(int))
    sd = ndimage.map_coordinates(sdf, (coord - lo).T, order=1, mode='constant', cval=50.0)
    return (nearest, sd)
