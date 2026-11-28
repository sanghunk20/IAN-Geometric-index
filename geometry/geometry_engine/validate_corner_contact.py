"""Independent enumeration of tooth-canal voxel contacts used as a consistency check."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage

def independent_faces(tooth, lumen, spacing):
    """Find physical neighbors via a KD-tree in index space, not production bit maps."""
    surface = tooth & ~ndimage.binary_erosion(tooth, structure=ndimage.generate_binary_structure(3, 1))
    cells = np.argwhere(surface)
    lum = np.argwhere(lumen)
    neighborhoods = cKDTree(lum).query_ball_point(cells, 1.0, p=np.inf)
    result = {}
    shape = np.asarray(tooth.shape)
    for p, ids in zip(cells, neighborhoods):
        if not ids:
            continue
        neighbors = lum[ids]
        for axis in range(3):
            for sign in (1, -1):
                q = p.copy()
                q[axis] += sign
                if ((q < 0) | (q >= shape)).any() or tooth[tuple(q)]:
                    continue
                support = neighbors[neighbors[:, axis] == q[axis]]
                if not len(support):
                    continue
                partner = min(support, key=lambda r: (float(np.sum(((r - q) * spacing) ** 2)), tuple(r)))
                result[tuple(p) + (axis, sign)] = partner
    return result
