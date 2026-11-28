"""Minimum distance between the third molar and the canal, measured between closed voxel cells."""


from itertools import product
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=int)


def minimum_distance(a, b, spacing):
    """Shortest distance (mm) between the voxel cells of mask a and mask b; 0 when they share a face, edge, or vertex.

    Each voxel is treated as a closed box of the voxel spacing. On a common grid the minimum distance
    between two unions of voxel boxes is attained between vertices of boundary voxels, so only those
    vertices are searched.
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = np.asarray(spacing, float)
    if a.shape != b.shape or s.shape != (3,) or np.any(s <= 0):
        raise ValueError('Common 3D grid and positive physical spacing required')
    if not a.any() or not b.any():
        raise ValueError('Both masks must be nonempty')

    def vertices(mask):
        boundary = mask & ~binary_erosion(mask)
        cells = np.argwhere(boundary)
        return np.unique((cells[:, None, :] + CORNERS).reshape(-1, 3), axis=0) * s
    va, vb = vertices(a), vertices(b)
    return float(cKDTree(vb).query(va)[0].min())
