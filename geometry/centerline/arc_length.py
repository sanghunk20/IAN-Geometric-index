"""Position along the centerline: s = 0 at the projection of the reference point, positive proximally."""


import numpy as np
from scipy.interpolate import splev
from centerline.smooth_centerline import build


def centerline_tck(comp, img, P_c):
    """C1 centerline that stays inside the canal voxels and the canal mesh used for measurement."""
    return build(comp, img, P_c)


def whole_centerline(comp, img, P_c, P_t, n_dense=40000):
    """Canal centerline inside the canal mask with the origin (s = 0) at the projection of P_c; P_t is kept for call compatibility."""
    tck = centerline_tck(comp, img, P_c)
    return arc_frame(tck, P_c, n_dense=n_dense)


def arc_frame(tck, reference_point, n_dense=40000):
    """Arc length along the centerline with s = 0 at the projection of reference_point (P_c); +s points posterior-superiorly (proximal)."""
    uu = np.linspace(0, 1, n_dense)
    Cp = np.array(splev(uu, tck)).T
    u0 = uu[np.argmin(np.linalg.norm(Cp - reference_point, axis=1))]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Cp, axis=0), axis=1))])
    arc -= np.interp(u0, uu, arc)
    d0 = np.array(splev(u0, tck, der=1))
    flip = d0 @ np.array([0, 0.4, 0.9]) < 0
    if flip:
        arc = -arc
    return dict(tck=tck, uu=uu, dP=Cp, dS=arc, flip=flip, u0=float(u0), s_lo=float(arc.min()), s_hi=float(arc.max()))
