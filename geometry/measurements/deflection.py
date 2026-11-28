"""Deflection: angle between the mean canal directions 3-8 mm proximal and distal to the reference point."""


import numpy as np
from scipy.interpolate import splev


DEFL_WIN = ((-8.0, -3.0), (3.0, 8.0))


def deflect(cl, s_grid_step=0.3):
    """Angle between the mean tangents of the two windows along the centerline arc length s (s = 0 at the projection of the reference point P_c)."""
    o = np.argsort(cl['dS'])
    out = []
    for a, b in DEFL_WIN:
        s = np.arange(a, b + 1e-09, s_grid_step)
        u = np.interp(s, cl['dS'][o], cl['uu'][o])
        d1 = np.array(splev(u, cl['tck'], der=1)).T
        if cl['flip']:
            d1 = -d1
        t = d1 / np.linalg.norm(d1, axis=1, keepdims=True)
        v = t.mean(0)
        out.append((v / np.linalg.norm(v), np.array(splev(u, cl['tck'])).T))
    ang = float(np.degrees(np.arccos(np.clip(abs(out[0][0] @ out[1][0]), -1, 1))))
    return (ang, out)
