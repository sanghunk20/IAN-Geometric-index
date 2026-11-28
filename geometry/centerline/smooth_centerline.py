"""Smooth (C1) canal centerline that stays inside the canal mask."""


import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from coordinates.conversion import voxel_to_physical
from centerline.minimum_cost_path import raw_path
from centerline.canal_guard import LumenGuard


SMOOTH_PASSES = 16
ROUNDING_FRACTION = 0.8


def connect(points, mask, img, guard):
    """Use interior chords; if one is unsafe, route through face-connected voxels."""
    idx = np.argwhere(mask)
    physical = voxel_to_physical(idx, img)
    tree = cKDTree(physical)
    lo = np.maximum(idx.min(0) - 1, 0)
    hi = np.minimum(idx.max(0) + 2, mask.shape)
    sub = mask[tuple((slice(a, b) for a, b in zip(lo, hi)))]
    edt = ndimage.distance_transform_edt(sub, sampling=np.asarray(img.GetSpacing())[::-1])
    cost = np.where(sub, 1 / (edt + 0.1), np.inf)
    answer = [points[0]]
    bridges = 0
    for end in points[1:]:
        start = answer[-1]
        if np.linalg.norm(end - start) < 1e-05:
            continue
        if guard.line_inside(start, end):
            answer.append(end)
            continue
        endpoints = []
        for p in (start, end):
            _, neighbors = tree.query(p, k=min(32, len(physical)))
            chosen = next((j for j in np.atleast_1d(neighbors) if guard.line_inside(p, physical[j])), None)
            if chosen is None:
                raise ValueError('Cannot connect path node to interior voxel graph')
            endpoints.append(chosen)
        a, b = [tuple(idx[j] - lo) for j in endpoints]
        solver = MCP_Geometric(cost, sampling=tuple((float(v) for v in img.GetSpacing()[::-1])), fully_connected=False)
        distance, _ = solver.find_costs([a], [b])
        if not np.isfinite(distance[b]):
            raise ValueError('Lumen has no face-connected interior route between path nodes')
        route = voxel_to_physical(np.asarray(solver.traceback(b)) + lo, img)
        for p in np.vstack([route, end]):
            if np.linalg.norm(p - answer[-1]) > 1e-05:
                if not guard.line_inside(answer[-1], p):
                    raise ValueError('Voxel route fails continuous lumen containment')
                answer.append(p)
        bridges += 1
    return (np.asarray(answer), bridges)


def smooth_inside(points, guard):
    result = points.copy()
    for _ in range(SMOOTH_PASSES):
        for i in range(1, len(result) - 1):
            p = (result[i - 1] + 2 * result[i] + result[i + 1]) / 4
            if guard.clearance(p) < 0.5 * guard.clearance(result[i]):
                continue
            if guard.line_inside(result[i - 1], p) and guard.line_inside(p, result[i + 1]):
                result[i] = p
    return result


def rounded_curve(points, guard):
    delta = np.diff(points, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if np.any(length < 1e-08):
        raise ValueError('Repeated centerline nodes')
    directions = delta / length[:, None]
    cuts = np.zeros(len(points))
    for i in range(1, len(points) - 1):
        if directions[i - 1] @ directions[i] < -0.999:
            raise ValueError('Reversing centerline path order')
        cuts[i] = min(ROUNDING_FRACTION * guard.clearance(points[i]), 0.35 * length[i - 1], 0.35 * length[i])
        if cuts[i] <= 1e-07:
            raise ValueError('No positive clearance for a smooth interior corner')
    primitives = []
    durations = []
    current = points[0]
    for i in range(1, len(points)):
        entry = points[i] - cuts[i] * directions[i - 1]
        distance = float(np.linalg.norm(entry - current))
        assert guard.line_inside(current, entry)
        primitives.append(np.asarray([current, current + (entry - current) / 3, current + 2 * (entry - current) / 3, entry]))
        durations.append(distance)
        if i < len(points) - 1:
            end = points[i] + cuts[i] * directions[i]
            assert cuts[i] < guard.clearance(points[i])
            primitives.append(np.asarray([entry, entry + 2 * (points[i] - entry) / 3, end + 2 * (points[i] - end) / 3, end]))
            durations.append(2 * cuts[i])
            current = end
    total = sum(durations)
    breaks = np.r_[0.0, np.cumsum(durations) / total]
    breaks[-1] = 1.0
    knots = np.r_[np.zeros(4), np.repeat(breaks[1:-1], 3), np.ones(4)]
    coefficients = np.vstack([*[p[:3] for p in primitives], primitives[-1][-1:]])
    for j in range(len(primitives) - 1):
        left = 3 * (primitives[j][3] - primitives[j][2]) / durations[j]
        right = 3 * (primitives[j + 1][1] - primitives[j + 1][0]) / durations[j + 1]
        np.testing.assert_allclose(left, right, atol=1e-08, rtol=1e-08)
    return ((knots, coefficients.T, 3), dict(primitives=len(primitives), minimum_node_clearance_mm=min((guard.clearance(p) for p in points)), continuous_containment_certified=True, C1_join_check=True))


def build(mask, img, pc, return_info=False):
    labels, n_components = ndimage.label(mask, ndimage.generate_binary_structure(3, 1))
    original_voxels = int(mask.sum())
    if n_components > 1:
        indices = np.argwhere(mask)
        near = indices[np.argmin(np.linalg.norm(voxel_to_physical(indices, img) - pc, axis=1))]
        mask = labels == labels[tuple(near)]
    guard = LumenGuard(mask, img)
    raw = raw_path(mask, img, pc, 10000.0)
    points, bridges = connect(raw, mask, img, guard)
    points = smooth_inside(points, guard)
    tck, info = rounded_curve(points, guard)
    info.update(raw_path_nodes=len(raw), safe_voxel_bridges=bridges, nodes=len(points), algorithm='distance_weighted_path_constrained_C1', guard_domains=['voxel_union', 'lumen_STL'], face_connected_components=int(n_components), excluded_disconnected_voxels=original_voxels - int(mask.sum()))
    return (tck, info) if return_info else tck
