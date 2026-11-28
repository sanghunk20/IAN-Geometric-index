"""Minimum-cost path through the canal mask (the centerline before smoothing)."""


import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric
from coordinates.conversion import voxel_to_physical_path


END_CAP_MM = 1.5


def raw_path(mask_a, img, P_c, seg_r):
    """Physical coordinates of the minimum-cost path through the canal mask (before smoothing)."""
    sx, sy, sz = img.GetSpacing()
    sp_zyx = (sz, sy, sx)
    idx_all = np.argwhere(mask_a)
    if len(idx_all) < 8:
        raise ValueError('centerline: lumen component has fewer than 8 voxels')
    pts_all = voxel_to_physical_path(idx_all, img)
    within = np.linalg.norm(pts_all - P_c, axis=1) <= seg_r
    idx = idx_all[within]
    if len(idx) < 8:
        raise ValueError('centerline: fewer than 8 lumen voxels within path radius')
    lo = np.maximum(idx.min(0) - 1, 0)
    hi = idx.max(0) + 2
    sub = np.zeros(tuple(hi - lo), bool)
    sub[tuple((idx - lo).T)] = True
    lab, _ = ndimage.label(sub, structure=np.ones((3, 3, 3), bool))
    p0 = tuple(idx[np.argmin(np.linalg.norm(pts_all[within] - P_c, axis=1))] - lo)
    comp = lab == (lab[p0] if lab[p0] > 0 else int(np.argmax(np.bincount(lab.ravel())[1:]) + 1))
    edt = ndimage.distance_transform_edt(comp, sampling=sp_zyx)
    unit = np.where(comp, 1.0, np.inf)

    def far(start):
        m = MCP_Geometric(unit, sampling=sp_zyx, fully_connected=True)
        cum, _ = m.find_costs([start])
        cum = np.where(comp, cum, -np.inf)
        cap = comp & (cum >= cum.max() - END_CAP_MM)
        return np.unravel_index(int(np.argmax(np.where(cap, edt, -1.0))), edt.shape)
    A = far(p0)
    B = far(A)
    mc = MCP_Geometric(np.where(comp, 1.0 / (edt + 0.1), np.inf), sampling=sp_zyx, fully_connected=True)
    mc.find_costs([A])
    path = np.array(mc.traceback(B), float)
    if len(path) < 8:
        raise ValueError('centerline: lumen path shorter than 8 voxels')
    return voxel_to_physical_path(path + lo, img)
