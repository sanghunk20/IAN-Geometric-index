"""Tests that keep the centerline inside the canal voxels and the canal mesh."""


import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from coordinates.conversion import physical_to_voxel
from measurements.mesh import surf


class LumenGuard:

    def __init__(self, mask, img):
        self.mask, self.img = (mask, img)
        self.spacing = np.asarray(img.GetSpacing())[::-1]
        vertices, faces = surf(mask, self.spacing)
        direction = np.asarray(img.GetDirection()).reshape(3, 3)
        vertices = np.asarray(img.GetOrigin()) + vertices[:, ::-1] @ direction.T
        self.tri = vertices[faces]
        centers = self.tri.mean(1)
        self.tree = cKDTree(centers)
        self.radius = np.linalg.norm(self.tri - centers[:, None], axis=2).max()
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]), axis=1)
        assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2), 'open lumen surface'
        d = np.array([0.811, 0.337, 0.481])
        d /= np.linalg.norm(d)
        e = np.cross(d, [0.0, 0.0, 1.0])
        e /= np.linalg.norm(e)
        self.d = d
        self.basis = np.stack([e, np.cross(d, e)], axis=1)
        projected = self.tri @ self.basis
        mid = projected.mean(1)
        self.ray_tree = cKDTree(mid)
        self.ray_radius = np.linalg.norm(projected - mid[:, None], axis=2).max()
        idx = np.argwhere(mask)
        lo = np.maximum(idx.min(0) - 1, 0)
        hi = np.minimum(idx.max(0) + 2, mask.shape)
        sub = mask[tuple((slice(a, b) for a, b in zip(lo, hi)))]
        self.lo, self.sub = (lo, sub)
        boundary = ndimage.binary_dilation(sub) & ~sub
        self.empty_centers = (np.argwhere(boundary) + lo) * self.spacing
        self.empty_tree = cKDTree(self.empty_centers)
        self.cache = {}

    def _inside_mesh(self, p):
        ids = self.ray_tree.query_ball_point(p @ self.basis, self.ray_radius + 1e-08)
        tri = self.tri[ids]
        e1, e2 = (tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        h = np.cross(self.d, e2)
        det = np.einsum('ij,ij->i', e1, h)
        ok = abs(det) > 1e-10
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
        z = p - tri[:, 0]
        u = inv * np.einsum('ij,ij->i', z, h)
        q = np.cross(z, e1)
        v = inv * (q @ self.d)
        t = inv * np.einsum('ij,ij->i', e2, q)
        hit = ok & (u >= -1e-09) & (v >= -1e-09) & (u + v <= 1 + 1e-09) & (t > 1e-08)
        ts = np.sort(t[hit])
        return bool((int(len(ts) > 0) + int((np.diff(ts) > 1e-07).sum())) % 2)

    def _mesh_distance(self, p):
        d0, _ = self.tree.query(p)
        a, b, c = np.moveaxis(self.tri[self.tree.query_ball_point(p, d0 + self.radius + 1e-08)], 1, 0)
        dot = lambda x, y: np.einsum('ij,ij->i', x, y)
        e, f, z = (b - a, c - a, p - a)
        ee, ef, ff = (dot(e, e), dot(e, f), dot(f, f))
        det = ee * ff - ef * ef
        v = np.divide(ff * dot(z, e) - ef * dot(z, f), det, out=np.zeros_like(det), where=det > 1e-20)
        w = np.divide(ee * dot(z, f) - ef * dot(z, e), det, out=np.zeros_like(det), where=det > 1e-20)
        delta = p - (a + v[:, None] * e + w[:, None] * f)
        dsq = np.where((det > 1e-20) & (v >= 0) & (w >= 0) & (v + w <= 1), dot(delta, delta), np.inf)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            t = np.clip(dot(p - start, edge) / np.maximum(dot(edge, edge), 1e-20), 0, 1)
            delta = p - (start + t[:, None] * edge)
            dsq = np.minimum(dsq, dot(delta, delta))
        return float(np.sqrt(dsq.min()))

    def clearance(self, p):
        """Radius of an interior ball shared by voxel union and the STL lumen."""
        key = tuple(np.round(p, 10))
        if key in self.cache:
            return self.cache[key]
        q = physical_to_voxel(np.asarray(p)[None], self.img)[0]
        i = np.floor(q + 0.5).astype(int)
        if not ((i >= 0) & (i < self.mask.shape)).all() or not self.mask[tuple(i)] or (not self._inside_mesh(p)):
            self.cache[key] = -1.0
            return -1.0
        loc = q * self.spacing
        d0, _ = self.empty_tree.query(loc)
        ids = self.empty_tree.query_ball_point(loc, d0 + np.linalg.norm(self.spacing) / 2 + 1e-08)
        delta = np.maximum(abs(self.empty_centers[ids] - loc) - self.spacing / 2, 0)
        cell_distance = float(np.linalg.norm(delta, axis=1).min())
        image_distance = float(np.min(np.minimum(q + 0.5, np.asarray(self.mask.shape) - 0.5 - q) * self.spacing))
        radius = min(cell_distance, image_distance, self._mesh_distance(p))
        self.cache[key] = radius
        return radius

    def line_inside(self, a, b, depth=0):
        """Certify each subsegment with a closed ball strictly inside both domains."""
        mid = (a + b) / 2
        half = float(np.linalg.norm(b - a) / 2)
        radius = self.clearance(mid)
        if radius >= half + 1e-06:
            return True
        if radius <= 1e-06 or depth >= 18:
            return False
        return self.line_inside(a, mid, depth + 1) and self.line_inside(mid, b, depth + 1)
