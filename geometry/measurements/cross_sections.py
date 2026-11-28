"""Canal cross-sections perpendicular to the centerline every 0.3 mm: area and minor-to-major axis ratio."""


import numpy as np
from scipy.interpolate import splev
from scipy.spatial import cKDTree
from measurements.mesh import surf
from measurements.stenosis_flattening import SEC_STEP


NEAR_MM = 9.0


def lumen_mesh(lumen, img):
    """Canal mesh: vertices in physical coordinates (x, y, z) and triangles."""
    sp = tuple((float(v) for v in img.GetSpacing()[::-1]))
    v, f = surf(lumen, sp)
    D = np.array(img.GetDirection()).reshape(3, 3)
    assert np.allclose(D, np.eye(3))
    return (np.array(img.GetOrigin()) + v[:, ::-1], f)


def _loops(segs_keys):
    """Link the per-triangle segments (edge key a, edge key b) into closed loops (ordered lists of edge keys)."""
    nb = {}
    for a, b in segs_keys:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    seen, loops = (set(), [])
    for start in nb:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = (None, start)
        while True:
            nxt = [k for k in nb[cur] if k != prev]
            if not nxt:
                break
            k = nxt[0]
            if k == start:
                break
            if k in seen:
                break
            loop.append(k)
            seen.add(k)
            prev, cur = (cur, k)
        if len(loop) >= 3 and all((len(nb[p]) == 2 for p in loop)) and all((b in nb[a] for a, b in zip(loop, loop[1:] + loop[:1]))):
            loops.append(loop)
    return loops


def _poly_stats(xy):
    """Area (positive) and area covariance matrix of a closed polygon."""
    x, y = (xy[:, 0], xy[:, 1])
    x1, y1 = (np.roll(x, -1), np.roll(y, -1))
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    if abs(A) < 1e-12:
        return (0.0, None)
    cx = ((x + x1) * cr).sum() / (6 * A)
    cy = ((y + y1) * cr).sum() / (6 * A)
    exx = ((x * x + x * x1 + x1 * x1) * cr).sum() / (12 * A)
    eyy = ((y * y + y * y1 + y1 * y1) * cr).sum() / (12 * A)
    exy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / (24 * A)
    cov = np.array([[exx - cx * cx, exy - cx * cy], [exy - cx * cy, eyy - cy * cy]])
    return (abs(A), cov)


def _inside(xy, p=(0.0, 0.0)):
    x, y = (xy[:, 0], xy[:, 1])
    x1, y1 = (np.roll(x, -1), np.roll(y, -1))
    c = ((y > p[1]) != (y1 > p[1])) & (p[0] < (x1 - x) * (p[1] - y) / np.where(y1 - y == 0, 1e-12, y1 - y) + x)
    return bool(c.sum() % 2)


def cut(V, F, tri_idx, c, t, R, U):
    """Cut the triangles with a plane (point c, normal t) and return the 2D coordinates of each loop."""
    tri = F[tri_idx]
    d = (V[tri] - c) @ t
    d = np.where(d == 0, 1e-09, d)
    pos = d > 0
    cross = pos.any(1) & ~pos.all(1)
    tri, d = (tri[cross], d[cross])
    keys, pts = ([], {})
    for tv, dv in zip(tri, d):
        e = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (dv[i] > 0) != (dv[j] > 0):
                a, b = (int(tv[i]), int(tv[j]))
                k = (min(a, b), max(a, b))
                if k not in pts:
                    da, db = (dv[i], dv[j]) if a == tv[i] else (dv[j], dv[i])
                    va, vb = (V[a], V[b])
                    w = da / (da - db)
                    P = va + w * (vb - va)
                    pts[k] = np.array([(P - c) @ R, (P - c) @ U])
                e.append(k)
        if len(e) == 2:
            keys.append((e[0], e[1]))
    return [np.array([pts[k] for k in lp]) for lp in _loops(keys) if len(lp) >= 3]


def section_profile_stl(tck, img, lumen, step=SEC_STEP):
    V, F = lumen_mesh(lumen, img)
    tree = cKDTree(V[F].mean(1))
    uu = np.linspace(0, 1, 40000)
    Cp = np.array(splev(uu, tck)).T
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Cp, axis=0), axis=1))])
    a = np.arange(0, arc[-1] + 1e-09, step)
    u = np.interp(a, arc, uu)
    cs = np.array(splev(u, tck)).T
    ts = np.array(splev(u, tck, der=1)).T
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)
    ref = np.array([0, 0, 1.0]) if abs(ts[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    R, U = rmf_frame(cs, ts, np.cross(ts[0], ref), 0)
    area = np.full(len(a), np.nan)
    ratio = np.full(len(a), np.nan)
    n_loops = np.zeros(len(a), int)
    contains = np.zeros(len(a), bool)
    for i in range(len(a)):
        idx = tree.query_ball_point(cs[i], NEAR_MM)
        if not idx:
            continue
        loops = cut(V, F, np.array(idx), cs[i], ts[i], R[i], U[i])
        n_loops[i] = len(loops)
        if not loops:
            continue
        stats = [_poly_stats(lp) for lp in loops]
        inn = [k for k, lp in enumerate(loops) if _inside(lp)]
        if inn:
            k = min(inn, key=lambda q: stats[q][0])
            contains[i] = True
        else:
            k = int(np.argmin([np.min(np.linalg.norm(lp, axis=1)) for lp in loops]))
        A, cov = stats[k]
        if np.isfinite(A) and A > 0:
            area[i] = A
        if np.isfinite(area[i]) and cov is not None and np.isfinite(cov).all():
            ev = np.linalg.eigvalsh(cov)
            if np.isfinite(ev).all() and ev[0] > 0:
                ratio[i] = float(np.sqrt(ev[0] / ev[1]))
    return dict(a=a, area=area, ratio=ratio, cs=cs, n_loops=n_loops, contains=contains)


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
