"""Contact determination, contact area, reference point, centerline position, stenosis/flattening profiles, and deflection."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree
import concepts as C
import contact_zone_profile as Z
CONTACT_RULE = 'corner_touch'
DEFL_WIN = ((-8.0, -3.0), (3.0, 8.0))
SURFACE_TIE_EPS_MM = 1e-07

def _crop(tooth, lumen, pad=4):
    idx = np.argwhere(tooth | lumen)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, tooth.shape)
    return (tuple((slice(a, b) for a, b in zip(lo, hi))), lo)

def contact_faces(tooth, lumen, sp_zyx):
    """Tooth boundary faces in contact with the canal (face, edge, or vertex contact); the matching canal voxel is chosen within the neighborhood used for the contact test."""
    return faces_for_rule(classify_faces(tooth, lumen, sp_zyx), CONTACT_RULE)

def contact_area_mesh(tooth, lumen, sp_zyx):
    """Contact area on the tooth mesh = sum of triangle area x fraction of contact vertices."""
    return mesh_area_rule(mesh_vertex_bits(tooth, lumen, sp_zyx), CONTACT_RULE)

def surf_phys(mask, img):
    sp = tuple((float(v) for v in img.GetSpacing()[::-1]))
    v, _ = C.surf(mask, sp)
    D = np.array(img.GetDirection()).reshape(3, 3)
    assert np.allclose(D, np.eye(3))
    return np.array(img.GetOrigin()) + v[:, ::-1]

def contact_point(tooth, lumen, img, faces):
    """Reference point; delegates to contact_point_rule so that a single definition is used."""
    return contact_point_rule(tooth, lumen, img, faces)

def whole_centerline(comp, img, P_c, P_t, n_dense=40000):
    """Canal centerline inside the canal mask with the origin (s = 0) at the projection of P_c; P_t is kept for call compatibility."""
    tck = centerline_tck(comp, img, P_c)
    return arc_frame(tck, P_c, n_dense=n_dense)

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

def site(img, tf2, dent, lumen, label, tooth_rule=Z.TOOTH_RULE):
    sp = tuple((float(v) for v in img.GetSpacing()[::-1]))
    tooth = Z.tooth_mask(tf2, dent, lumen, label, rule=tooth_rule)
    faces = contact_faces(tooth, lumen, sp)
    P_t, P_c, src = contact_point(tooth, lumen, img, faces)
    comp, _ = Z.lumen_component(lumen, P_c, img)
    cl = whole_centerline(comp, img, P_c, P_t)
    if len(faces['gap']):
        _, j = cKDTree(cl['dP']).query(C.phys(faces['lum'], img))
        sv = cl['dS'][j]
        zone = (float(sv.min()), float(sv.max()))
    else:
        zone = (0.0, 0.0)
    ang, wins = deflect(cl)
    return dict(tooth=tooth, comp=comp, centerline_mask='lumen', tooth_rule=tooth_rule, contact_rule=CONTACT_RULE, faces=faces, P_t=P_t, P_c=P_c, src=src, cl=cl, zone=zone, contact_area_face=float(faces['area'].sum()), contact_area_mesh=contact_area_mesh(tooth, lumen, sp), deflect_deg=ang, wins=wins)
FLAGS = ('F0', 'D0s', 'D0x', 'S1', 'D1s', 'D1x', 'S2')
FLAG_GAP = {'F0': 0, 'D0s': 1, 'D0x': 1, 'S1': 1, 'D1s': 1, 'D1x': 1, 'S2': 2}
RULES = {'touch': ('F0',), 'corner_touch': ('F0', 'D0s', 'D0x'), 'straight1': ('F0', 'S1'), 'diag_slice': ('F0', 'D0s', 'S1', 'D1s'), 'diag_all': ('F0', 'D0s', 'D0x', 'S1', 'D1s', 'D1x'), 'straight2': ('F0', 'S1', 'S2')}
_BIT = {f: 1 << i for i, f in enumerate(FLAGS)}
RULE_BITS = {k: sum((_BIT[f] for f in v)) for k, v in RULES.items()}
SEC_STEP = 0.3
SMOOTH_N = 5
SEARCH_MM = 5.0
BASE_MM = (5.0, 10.0)
BASE_MIN_SEC = 4
BASE_MIN_TOTAL_SEC = 5

def _shift(a, off):
    """out[x] = a[x + off] (np.roll; used only on cropped arrays with a margin of at least 4 voxels)."""
    return np.roll(a, shift=tuple((-o for o in off)), axis=(0, 1, 2))

def flag_maps(l, ax, sg):
    """Face direction n = sg * e_ax. For each outside-voxel position q, a boolean array per contact category (dict flag -> bool array)."""
    n = [0, 0, 0]
    n[ax] = sg
    oth = [k for k in range(3) if k != ax]

    def at(k_n, o):
        off = [k_n * n[i] for i in range(3)]
        off[oth[0]] += o[0]
        off[oth[1]] += o[1]
        return _shift(l, off)
    M = {'F0': at(0, (0, 0)), 'S1': at(1, (0, 0)), 'S2': at(2, (0, 0))}
    for f in ('D0s', 'D0x', 'D1s', 'D1x'):
        M[f] = np.zeros_like(l)
    for o in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]:
        cross = ax == 0 or o[0] != 0
        k = 'x' if cross else 's'
        M['D0' + k] |= at(0, o)
        M['D1' + k] |= at(1, o)
    return M

def classify_faces(tooth, lumen, sp_zyx, canal=None):
    """All tooth boundary faces with at least one contact category. Returns a dict (global indices): p, q, lum (canal voxel nearest to q),
    bits (category bits), axis, sign, area (mm^2), q_canal (whether q lies on the canal label), q2_canal (second gap voxel for S2)."""
    bs, lo = _crop(tooth, lumen)
    t, l = (tooth[bs], lumen[bs])
    cn = canal[bs] if canal is not None else np.zeros_like(t)
    _, ind = ndimage.distance_transform_edt(~l, sampling=sp_zyx, return_indices=True)
    sz, sy, sx = sp_zyx
    farea = {0: sy * sx, 1: sz * sx, 2: sz * sy}
    out = {k: [] for k in ('p', 'bits', 'axis', 'sign', 'area', 'q_canal', 'q2_canal')}
    for ax in range(3):
        for sg in (1, -1):
            n = [0, 0, 0]
            n[ax] = sg
            M = flag_maps(l, ax, sg)
            bits = np.zeros(t.shape, np.int16)
            for f in FLAGS:
                bits |= (_shift(M[f], n) * _BIT[f]).astype(np.int16)
            hit = t & ~_shift(t, n) & (bits > 0)
            p = np.argwhere(hit)
            if not len(p):
                continue
            out['p'].append(p)
            out['bits'].append(bits[hit])
            out['axis'].append(np.full(len(p), ax))
            out['sign'].append(np.full(len(p), sg))
            out['area'].append(np.full(len(p), farea[ax]))
            out['q_canal'].append(_shift(cn, n)[hit])
            out['q2_canal'].append(_shift(cn, [2 * v for v in n])[hit])
    if not out['p']:
        z = np.zeros((0, 3), int)
        return dict(p=z, q=z, lum=z, corner_lum=z, bits=np.zeros(0, np.int16), axis=np.zeros(0, int), sign=np.zeros(0, int), area=np.zeros(0), q_canal=np.zeros(0, bool), q2_canal=np.zeros(0, bool))
    r = {k: np.concatenate(v) for k, v in out.items()}
    off = np.zeros((len(r['p']), 3), int)
    off[np.arange(len(off)), r['axis']] = r['sign']
    q = r['p'] + off
    lum = np.stack([ind[k][tuple(q.T)] for k in range(3)], 1)
    r.update(p=r['p'] + lo, q=q + lo, lum=lum + lo)
    corner = r['bits'] & RULE_BITS['corner_touch'] > 0
    r['corner_lum'] = r['q'].copy()
    r['corner_lum'][corner] = corner_partners(r['q'][corner], r['axis'][corner], lumen, sp_zyx)
    return r

def corner_partners(q, axes, lumen, sp_zyx):
    """Canal voxel physically closest to q among the 3x3 neighbors at the same face-normal position as q.

    For direct face contact this is q itself. Distance ties are broken in z, y, x lexicographic order. p + 2n is not a candidate.
    """
    result = q.copy()
    shape = np.asarray(lumen.shape)
    for ax in range(3):
        select = axes == ax
        if not select.any():
            continue
        other = [k for k in range(3) if k != ax]
        offsets = np.zeros((9, 3), int)
        offsets[:, other] = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        candidates = q[select, None, :] + offsets[None, :, :]
        inside = ((candidates >= 0) & (candidates < shape)).all(2)
        valid = np.zeros(inside.shape, bool)
        valid[inside] = lumen[tuple(candidates[inside].T)]
        if not valid.any(1).all():
            raise ValueError('corner contact without supporting lumen neighbor')
        distance2 = np.sum((offsets * np.asarray(sp_zyx)) ** 2, axis=1)
        choice = np.argmin(np.where(valid, distance2[None, :], np.inf), axis=1)
        result[select] = candidates[np.arange(len(choice)), choice]
    return result

def face_gap(bits, rule):
    """Gap level of each face within the rule (smallest level among the rule categories); faces outside the rule get 99."""
    g = np.full(len(bits), 99)
    for f in RULES[rule]:
        g = np.where(bits & _BIT[f] > 0, np.minimum(g, FLAG_GAP[f]), g)
    return g

def faces_for_rule(cf, rule):
    """Faces from classify_faces that satisfy the rule (same keys as contact_faces, plus gap)."""
    m = cf['bits'] & RULE_BITS[rule] > 0
    d = {k: v[m] for k, v in cf.items()}
    if rule == 'corner_touch':
        d['unrestricted_lum'] = d['lum'].copy()
        d['lum'] = d['corner_lum'].copy()
    d['gap'] = face_gap(d['bits'], rule)
    return d

def mesh_vertex_bits(tooth, lumen, sp_zyx):
    """For each vertex of the tooth surface mesh (marching cubes): contact category bits of the outside voxel q, triangles, and triangle areas."""
    st, ft = C.surf(tooth, sp_zyx)
    if st is None:
        return None
    bs, lo0 = _crop(tooth, lumen, pad=4)
    lum_c = lumen[bs]
    vi = st / np.array(sp_zyx)
    half = np.abs(vi - np.floor(vi) - 0.5) < 0.001
    ax = np.argmax(half, axis=1)
    lo = np.floor(vi).astype(int)
    lo[~half] = np.rint(vi[~half]).astype(int)
    hi = lo.copy()
    hi[np.arange(len(vi)), ax] += 1
    sh = np.array(tooth.shape)
    ok = np.all((lo >= 0) & (hi < sh), axis=1)
    t_lo = np.zeros(len(vi), bool)
    t_lo[ok] = tooth[tuple(lo[ok].T)]
    q = np.where(t_lo[:, None], hi, lo)
    sgn = np.where(t_lo, 1, -1)
    qc = q - lo0
    inside = ok & np.all((qc >= 0) & (qc < np.array(lum_c.shape)), axis=1)
    vb = np.zeros(len(vi), np.int16)
    for a_ in range(3):
        for s_ in (1, -1):
            m = inside & (ax == a_) & (sgn == s_)
            if not m.any():
                continue
            M = flag_maps(lum_c, a_, s_)
            for f in FLAGS:
                vb[m] |= (M[f][tuple(qc[m].T)] * _BIT[f]).astype(np.int16)
    area, _ = C.v_edge(ft, st)
    return dict(st=st, ft=ft, vbits=vb, tri_area=area)

def mesh_area_rule(mv, rule):
    """Mesh contact area: sum of triangle area x (fraction of vertices in contact under the rule)."""
    if mv is None:
        return np.nan
    c = mv['vbits'] & RULE_BITS[rule] > 0
    return float((mv['tri_area'] * c[mv['ft']].mean(1)).sum())

def contact_point_rule(tooth, lumen, img, f):
    """Reference point: mean of all contact faces, or, without contact, mean of the closest surface vertices.

    With contact, the tooth/canal voxel pair of each contact face is weighted equally (not area-weighted).
    Without contact, each vertex of the closest vertex pairs is counted once.
    """
    if len(f['gap']):
        return (C.phys(f['p'], img).mean(0), C.phys(f['lum'], img).mean(0), 'all_contact_faces')
    st = np.unique(surf_phys(tooth, img), axis=0)
    sl = np.unique(surf_phys(lumen, img), axis=0)
    d = cKDTree(sl).query(st)[0]
    reverse = cKDTree(st).query(sl)[0]
    threshold = float(d.min()) + SURFACE_TIE_EPS_MM
    return (st[d <= threshold].mean(0), sl[reverse <= threshold].mean(0), 'minimum_surface_vertices')

def centerline_tck(comp, img, P_c):
    """C1 centerline that stays inside the canal voxels and the canal mesh used for measurement."""
    from constrained_centerline import build
    return build(comp, img, P_c)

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

def moving_nanmedian(y, n=SMOOTH_N):
    """Moving median of valid neighboring values; positions that could not be computed remain missing."""
    h = n // 2
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        if not np.isfinite(y[i]):
            continue
        w = y[max(i - h, 0):i + h + 1]
        if np.isfinite(w).any():
            out[i] = np.nanmedian(w)
    return out

def compression_one(s, y, zone, search=SEARCH_MM, base=BASE_MM, min_sec=BASE_MIN_SEC, min_total_sec=BASE_MIN_TOTAL_SEC):
    """(1 - min[smoothed y / expected y]) x 100 within the search segment [z0 - 5, z1 + 5].

    Expected values come from reference sections 5-10 mm beyond each end of the contact segment.
    If each side has at least 1 section and the total is at least 5, all reference sections are used in an equally weighted linear regression.
    If one side has no section and the other has at least 4, the median of that side is used. Otherwise NaN.
    Returns dict(value, s_at, sides ('both'/'lo'/'hi'/'none'), n_lo, n_hi, value_const, baseline_method)."""
    o = np.argsort(s)
    s, y = (s[o], y[o])
    ys = moving_nanmedian(y)
    z0, z1 = zone
    ok = np.isfinite(ys)
    lo_b = ok & (s >= z0 - base[1]) & (s <= z0 - base[0])
    hi_b = ok & (s >= z1 + base[0]) & (s <= z1 + base[1])
    srch = ok & (s >= z0 - search) & (s <= z1 + search)
    n_lo, n_hi = (int(lo_b.sum()), int(hi_b.sum()))
    if n_lo >= 1 and n_hi >= 1 and (n_lo + n_hi >= min_total_sec):
        sides, use = ('both', lo_b | hi_b)
    elif n_hi == 0 and n_lo >= min_sec:
        sides, use = ('lo', lo_b)
    elif n_lo == 0 and n_hi >= min_sec:
        sides, use = ('hi', hi_b)
    else:
        sides, use = ('none', np.zeros_like(lo_b))
    method = 'linear_bilateral' if sides == 'both' else 'median_unilateral' if sides != 'none' else 'none'
    res = dict(value=np.nan, s_at=np.nan, sides=sides, n_lo=n_lo, n_hi=n_hi, value_const=np.nan, n_search=int(srch.sum()), baseline_method=method, baseline_min=np.nan, baseline_max=np.nan, baseline_valid=False)
    if sides == 'none' or not srch.any():
        return res
    reference_median = float(np.median(ys[use]))
    trend = np.polyval(np.polyfit(s[use], ys[use], 1), s) if sides == 'both' else np.full(len(s), reference_median)
    res.update(baseline_min=float(np.min(trend[srch])), baseline_max=float(np.max(trend[srch])))
    if not np.isfinite(trend[srch]).all() or np.any(trend[srch] <= 0):
        return res
    res['baseline_valid'] = True
    r = ys[srch] / trend[srch]
    k = int(np.nanargmin(r))
    res.update(value=float((1 - r[k]) * 100), s_at=float(s[srch][k]))
    if np.isfinite(reference_median) and reference_median > 0:
        res['value_const'] = float((1 - np.nanmin(ys[srch] / reference_median)) * 100)
    return res
