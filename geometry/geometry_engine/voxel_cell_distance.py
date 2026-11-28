"""Exact distance between unions of closed, axis-aligned voxel cells.

The shared image direction must be orthonormal. Translation/rotation then do
not change distance. A voxel centred at i spans [(i-.5)*s,(i+.5)*s].
"""
from itertools import product
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=int)


def minimum_distance(a, b, spacing):
    """Return exact cell-boundary distance and independently verified distance.

    On a common grid, endpoints attain every coordinate interval gap; thus
    nearest voxel vertices attain the minimum cell distance. Interior cells
    cannot be a strictly closest pair for disjoint unions, so boundary cells
    suffice. An independent all-cell centre search verifies the answer.
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    s = np.asarray(spacing, float)
    if a.shape != b.shape or s.shape != (3,) or np.any(s <= 0):
        raise ValueError('Common 3D grid and positive physical spacing required')
    if not a.any() or not b.any():
        raise ValueError('Both masks must be nonempty')
    ia, ib = np.argwhere(a), np.argwhere(b)
    # Independent integer-coordinate Chebyshev neighbour test, all cells.
    near, _ = cKDTree(ib).query(ia, p=np.inf)
    touching = bool(near.min() <= 1)
    def vertices(mask):
        boundary = mask & ~binary_erosion(mask)
        cells = np.argwhere(boundary)
        return np.unique((cells[:, None, :] + CORNERS).reshape(-1, 3), axis=0) * s
    va, vb = vertices(a), vertices(b)
    primary = float(cKDTree(vb).query(va)[0].min())
    if touching:
        independent = 0.0
    else:
        ca, cb = ia*s, ib*s
        tree = cKDTree(cb)
        nearest, jj = tree.query(ca)
        gaps = np.maximum(np.abs(ia-ib[jj])-1, 0)*s
        upper = float(np.linalg.norm(gaps, axis=1).min())
        # Triangle inequality: any better cell pair has centres within this.
        radius = upper + np.linalg.norm(s) + 1e-10
        independent = upper
        for i in np.flatnonzero(nearest <= radius):
            js = tree.query_ball_point(ca[i], radius)
            ds = np.linalg.norm(np.maximum(np.abs(ia[i]-ib[js])-1, 0)*s, axis=1)
            independent = min(independent, float(ds.min()))
    np.testing.assert_allclose(primary, independent, atol=1e-10, rtol=0)
    assert (primary == 0) == touching
    return primary, independent


def self_check():
    rng = np.random.default_rng(618)
    for n in range(80):
        a, b = rng.random((5, 6, 7)) < .025, rng.random((5, 6, 7)) < .025
        a[0, 0, 0] = b[-1, -1, -1] = True
        b &= ~a
        s = rng.uniform(.12, .8, 3)
        ia, ib = np.argwhere(a), np.argwhere(b)
        brute = np.linalg.norm(np.maximum(np.abs(ia[:, None]-ib[None, :])-1, 0)*s, axis=2).min()
        actual, _ = minimum_distance(a, b, s)
        np.testing.assert_allclose(actual, brute, atol=1e-12, rtol=0)
    for start, expected in [((5, 2, 2), 0), ((5, 5, 2), 0), ((5, 5, 5), 0), ((6, 2, 2), .46)]:
        a = np.zeros((14, 14, 14), bool); b = a.copy(); a[2:5, 2:5, 2:5] = True
        b[tuple(slice(v, v+3) for v in start)] = True
        np.testing.assert_allclose(minimum_distance(a, b, [.46]*3)[0], expected, atol=1e-12)
    return dict(random_brute_force_cases=80,contact_gap_cases=4,passed=True)

