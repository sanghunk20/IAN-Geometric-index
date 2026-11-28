"""Generalized winding number for point-in-mesh tests."""
from __future__ import annotations

import numpy as np

def winding(tri, points):
    result = []
    for point in points:
        a, b, c = np.moveaxis(tri - point, 1, 0)
        la, lb, lc = [np.linalg.norm(x, axis=1) for x in (a, b, c)]
        dot = lambda u, v: np.einsum('ij,ij->i', u, v)
        num = dot(a, np.cross(b, c))
        den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
        result.append(np.sum(2 * np.arctan2(num, den)) / (4 * np.pi))
    return np.asarray(result)
