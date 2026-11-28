"""Contact between the third molar and the canal: contact faces, contact area, and the reference point."""


import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from coordinates.conversion import voxel_to_physical
from measurements.mesh import surf, v_edge


CONTACT_RULE = 'corner_touch'
SURFACE_TIE_EPS_MM = 1e-07
FLAGS = ('F0', 'D0s', 'D0x', 'S1', 'D1s', 'D1x', 'S2')
FLAG_GAP = {'F0': 0, 'D0s': 1, 'D0x': 1, 'S1': 1, 'D1s': 1, 'D1x': 1, 'S2': 2}
RULES = {'touch': ('F0',), 'corner_touch': ('F0', 'D0s', 'D0x'), 'straight1': ('F0', 'S1'), 'diag_slice': ('F0', 'D0s', 'S1', 'D1s'), 'diag_all': ('F0', 'D0s', 'D0x', 'S1', 'D1s', 'D1x'), 'straight2': ('F0', 'S1', 'S2')}
_BIT = {f: 1 << i for i, f in enumerate(FLAGS)}
RULE_BITS = {k: sum((_BIT[f] for f in v)) for k, v in RULES.items()}


def _crop(tooth, lumen, pad=4):
    idx = np.argwhere(tooth | lumen)
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, tooth.shape)
    return (tuple((slice(a, b) for a, b in zip(lo, hi))), lo)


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


def contact_faces(tooth, lumen, sp_zyx):
    """Tooth boundary faces in contact with the canal (face, edge, or vertex contact); the matching canal voxel is chosen within the neighborhood used for the contact test."""
    return faces_for_rule(classify_faces(tooth, lumen, sp_zyx), CONTACT_RULE)


def mesh_vertex_bits(tooth, lumen, sp_zyx):
    """For each vertex of the tooth surface mesh (marching cubes): contact category bits of the outside voxel q, triangles, and triangle areas."""
    st, ft = surf(tooth, sp_zyx)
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
    area, _ = v_edge(ft, st)
    return dict(st=st, ft=ft, vbits=vb, tri_area=area)


def mesh_area_rule(mv, rule):
    """Mesh contact area: sum of triangle area x (fraction of vertices in contact under the rule)."""
    if mv is None:
        return np.nan
    c = mv['vbits'] & RULE_BITS[rule] > 0
    return float((mv['tri_area'] * c[mv['ft']].mean(1)).sum())


def contact_area_mesh(tooth, lumen, sp_zyx):
    """Contact area on the tooth mesh = sum of triangle area x fraction of contact vertices."""
    return mesh_area_rule(mesh_vertex_bits(tooth, lumen, sp_zyx), CONTACT_RULE)


def surf_phys(mask, img):
    sp = tuple((float(v) for v in img.GetSpacing()[::-1]))
    v, _ = surf(mask, sp)
    D = np.array(img.GetDirection()).reshape(3, 3)
    assert np.allclose(D, np.eye(3))
    return np.array(img.GetOrigin()) + v[:, ::-1]


def contact_point(tooth, lumen, img, faces):
    """Reference point; delegates to contact_point_rule so that a single definition is used."""
    return contact_point_rule(tooth, lumen, img, faces)


def contact_point_rule(tooth, lumen, img, f):
    """Reference point: mean of all contact faces, or, without contact, mean of the closest surface vertices.

    With contact, the tooth/canal voxel pair of each contact face is weighted equally (not area-weighted).
    Without contact, each vertex of the closest vertex pairs is counted once.
    """
    if len(f['gap']):
        return (voxel_to_physical(f['p'], img).mean(0), voxel_to_physical(f['lum'], img).mean(0), 'all_contact_faces')
    st = np.unique(surf_phys(tooth, img), axis=0)
    sl = np.unique(surf_phys(lumen, img), axis=0)
    d = cKDTree(sl).query(st)[0]
    reverse = cKDTree(st).query(sl)[0]
    threshold = float(d.min()) + SURFACE_TIE_EPS_MM
    return (st[d <= threshold].mean(0), sl[reverse <= threshold].mean(0), 'minimum_surface_vertices')
