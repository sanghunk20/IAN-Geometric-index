"""Checks that the canal centerline stays inside the canal mask and the canal mesh."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import splev
from scipy.spatial import cKDTree
import audit_contact_centerline as A
import index_algorithm_prototype as X
BOUNDARY_EPS = 1e-07

class Surface:

    def __init__(self, vertices, faces):
        self.vertices, self.faces = (vertices, faces)
        self.tri = vertices[faces]
        self.centers = self.tri.mean(1)
        self.radius = np.linalg.norm(self.tri - self.centers[:, None], axis=2).max()
        self.tree = cKDTree(self.centers)
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.closed = bool((counts == 2).all())
        assert self.closed, 'Lumen mesh is not closed'
        directions = np.array([[1.0, 0.371, 0.529], [0.217, 1.0, 0.613], [0.431, 0.193, 1.0]])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        self.rays = []
        for d in directions:
            a = np.cross(d, [0.0, 0.0, 1.0])
            a /= np.linalg.norm(a)
            basis = np.stack([a, np.cross(d, a)], axis=1)
            projected = self.tri @ basis
            centers = projected.mean(1)
            radius = np.linalg.norm(projected - centers[:, None], axis=2).max()
            self.rays.append((d, basis, cKDTree(centers), radius))

    def contains(self, points):
        flags = []
        for d, basis, tree, radius in self.rays:
            neighbors = tree.query_ball_point(points @ basis, radius + 1e-08)
            result = []
            for p, ids in zip(points, neighbors):
                tri = self.tri[ids]
                e1, e2 = (tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                h = np.cross(d, e2)
                det = np.einsum('ij,ij->i', e1, h)
                valid = abs(det) > 1e-10
                inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
                z = p - tri[:, 0]
                u = inv * np.einsum('ij,ij->i', z, h)
                q = np.cross(z, e1)
                v = inv * (q @ d)
                t = inv * np.einsum('ij,ij->i', e2, q)
                hit = valid & (u >= -1e-09) & (v >= -1e-09) & (u + v <= 1 + 1e-09) & (t > 1e-08)
                ts = np.sort(t[hit])
                count = int(len(ts) > 0) + int((np.diff(ts) > 1e-07).sum())
                result.append(bool(count % 2))
            flags.append(result)
        return np.asarray(flags).T

    def distance(self, point):
        """Exact distance to candidate triangles; centroid radius bounds the search."""
        d0, _ = self.tree.query(point)
        tri = self.tri[self.tree.query_ball_point(point, d0 + self.radius + 1e-08)]
        a, b, c = (tri[:, 0], tri[:, 1], tri[:, 2])
        e0, e1, ap = (b - a, c - a, point - a)
        dot = lambda u, v: np.einsum('ij,ij->i', u, v)
        d00, d01, d11 = (dot(e0, e0), dot(e0, e1), dot(e1, e1))
        den = d00 * d11 - d01 * d01
        v = np.divide(d11 * dot(ap, e0) - d01 * dot(ap, e1), den, out=np.zeros_like(den), where=den > 1e-20)
        w = np.divide(d00 * dot(ap, e1) - d01 * dot(ap, e0), den, out=np.zeros_like(den), where=den > 1e-20)
        proj = a + v[:, None] * e0 + w[:, None] * e1
        dsq = np.where((den > 1e-20) & (v >= 0) & (w >= 0) & (v + w <= 1), dot(point - proj, point - proj), np.inf)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            t = np.clip(dot(point - start, edge) / np.maximum(dot(edge, edge), 1e-20), 0, 1)
            delta = point - (start + t[:, None] * edge)
            dsq = np.minimum(dsq, dot(delta, delta))
        return float(np.sqrt(dsq.min()))

def regions(s, zone, has_contact):
    lo, hi = zone
    search = (s >= lo - X.SEARCH_MM) & (s <= hi + X.SEARCH_MM)
    base = (s >= lo - X.BASE_MM[1]) & (s <= lo - X.BASE_MM[0]) | (s >= hi + X.BASE_MM[0]) & (s <= hi + X.BASE_MM[1])
    bend = np.zeros(len(s), bool)
    for a, b in X.DEFL_WIN:
        bend |= (s >= a) & (s <= b)
    return {'full': np.ones(len(s), bool), 'work': (s >= min(lo - 10, -8)) & (s <= max(hi + 10, 8)), 'used': search | base | bend, 'contact': (s >= lo) & (s <= hi) & has_contact, 'search': search, 'baseline': base, 'deflection': bend}

def sample(cl, step):
    s = np.r_[np.arange(cl['s_lo'], cl['s_hi'], step), cl['s_hi']]
    order = np.argsort(cl['dS'])
    u = np.interp(s, cl['dS'][order], cl['uu'][order])
    points = np.array(splev(u, cl['tck'])).T
    ts = np.array(splev(u, cl['tck'], der=1)).T
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)
    return (s, points, ts)

def classify(surface, lumen, img, s, points, zone, has_contact):
    voxel, sdf = A.signed_membership(lumen, img, points)
    flags = surface.contains(points)
    agree = (flags == flags[:, :1]).all(1)
    candidate = ~flags.all(1)
    distance = np.zeros(len(points))
    for i in np.flatnonzero(candidate):
        distance[i] = surface.distance(points[i])
    boundary = candidate & (distance <= BOUNDARY_EPS)
    assert (agree | boundary).all(), 'Ray directions disagree away from surface'
    outside = ~flags[:, 0] & ~boundary
    masks = regions(s, zone, has_contact)
    counts = {}
    for name, mask in masks.items():
        counts[f'{name}_samples'] = int(mask.sum())
        counts[f'{name}_outside_mesh'] = int((mask & outside).sum())
        counts[f'{name}_outside_voxel'] = int((mask & ~voxel).sum())
        counts[f'{name}_outside_sdf'] = int((mask & (sdf > 0)).sum())
        counts[f'{name}_max_outside_mm'] = float(np.max(distance[mask & outside], initial=0))
    return (counts, dict(s=s, points=points, mesh_outside=outside, mesh_distance=distance, voxel_inside=voxel, sdf=sdf, ray_agree=agree, boundary=boundary))
