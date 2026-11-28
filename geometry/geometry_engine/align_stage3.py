"""Coordinate conversion and rotation-minimizing frames along the canal centerline."""
from __future__ import annotations

import numpy as np
END_CAP_MM = 1.5

def phys(idx_zyx, img):
    xyz = idx_zyx[:, ::-1].astype(float)
    D = np.array(img.GetDirection()).reshape(3, 3)
    sp = np.array(img.GetSpacing())
    og = np.array(img.GetOrigin())
    return og + (D @ (sp * xyz).T).T

def phys_to_arraycoord(P, img):
    """Physical mm coordinates (P: (..., 3)) to continuous array indices (z, y, x); general direction matrix."""
    D = np.array(img.GetDirection()).reshape(3, 3)
    sp = np.array(img.GetSpacing())
    og = np.array(img.GetOrigin())
    idx_xyz = (np.linalg.inv(D) @ (P.reshape(-1, 3) - og).T).T / sp
    return idx_xyz[:, ::-1].reshape(P.shape)

def _rmf_step(r_i, t_i, c_i, c_next, t_next):
    """One double-reflection step: propagate frame axis r_i (at c_i, t_i) to c_next, t_next."""
    v1 = c_next - c_i
    c1 = v1 @ v1
    rL = r_i - 2 / c1 * (v1 @ r_i) * v1 if c1 > 0 else r_i
    v2 = t_next - (t_i - 2 / c1 * (v1 @ t_i) * v1 if c1 > 0 else t_i)
    c2 = v2 @ v2
    r_n = rL - 2 / c2 * (v2 @ rL) * v2 if c2 > 0 else rL
    r_n -= r_n @ t_next * t_next
    return r_n / np.linalg.norm(r_n)

def rmf_frame(cs, ts, r0, k0):
    """Rotation-minimizing frame (double reflection), anchored with r0 at s = 0 (index k0) and propagated in both directions."""
    L = len(cs)
    R = np.zeros((L, 3))
    U = np.zeros((L, 3))
    r = r0 - r0 @ ts[k0] * ts[k0]
    r /= np.linalg.norm(r)
    R[k0] = r
    U[k0] = np.cross(ts[k0], r)
    for i in range(k0, L - 1):
        R[i + 1] = _rmf_step(R[i], ts[i], cs[i], cs[i + 1], ts[i + 1])
        U[i + 1] = np.cross(ts[i + 1], R[i + 1])
    for i in range(k0, 0, -1):
        R[i - 1] = _rmf_step(R[i], ts[i], cs[i], cs[i - 1], ts[i - 1])
        U[i - 1] = np.cross(ts[i - 1], R[i - 1])
    return (R, U)
