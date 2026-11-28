"""Measures the five geometric variables for one side and records quality-control flags."""
from __future__ import annotations
from voxel_cell_distance import minimum_distance

import numpy as np
from scipy import ndimage
import concepts as C
import index_algorithm_prototype as X
import section_profile_stl as S
import audit_lumen_containment as V
import validate_corner_contact as K

def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and (not np.isfinite(obj)):
        return None
    return obj

def components(mask):
    result = dict(voxels=int(mask.sum()))
    for connectivity in (1, 3):
        labels, n = ndimage.label(mask, ndimage.generate_binary_structure(3, connectivity))
        sizes = np.bincount(labels.ravel())[1:]
        result[f'n_{(6 if connectivity == 1 else 26)}'] = n
        result[f'secondary_voxels_{(6 if connectivity == 1 else 26)}'] = int(sizes.sum() - sizes.max(initial=0))
    return result

def independent_compression(s, y, zone):
    """Check reference fit with centered sums; do not use production polyfit."""
    order = np.argsort(s)
    s, y = (s[order], y[order])
    smooth = np.array([np.median(y[max(0, i - 2):i + 3][np.isfinite(y[max(0, i - 2):i + 3])]) if np.isfinite(v) else np.nan for i, v in enumerate(y)])
    finite = np.isfinite(smooth)
    lo = finite & (s >= zone[0] - 10) & (s <= zone[0] - 5)
    hi = finite & (s >= zone[1] + 5) & (s <= zone[1] + 10)
    search = finite & (s >= zone[0] - 5) & (s <= zone[1] + 5)
    if lo.sum() and hi.sum() and (lo.sum() + hi.sum() >= 5):
        use = lo | hi
        xx, yy = (s[use], smooth[use])
        slope = np.sum((xx - xx.mean()) * (yy - yy.mean())) / np.sum((xx - xx.mean()) ** 2)
        den = yy.mean() + slope * (s[search] - xx.mean())
    elif lo.sum() >= 4 and (not hi.any()) or (hi.sum() >= 4 and (not lo.any())):
        den = np.full(int(search.sum()), np.median(smooth[lo | hi]))
    else:
        return np.nan
    if not search.any() or not np.isfinite(den).all() or (den <= 0).any():
        return np.nan
    return float(100 * (1 - np.min(smooth[search] / den)))

def measure(img, labels, lumen, folder):
    tf2 = np.where(labels == 2, 24, 0).astype(np.uint8)
    dent = np.where(labels == 1, C.CANAL, 0).astype(np.uint8)
    r = X.site(img, tf2, dent, lumen, 24)
    tooth, faces, cl = (r['tooth'], r['faces'], r['cl'])
    expected_tooth = C.largest_cc(labels == 2) & ~lumen
    assert np.array_equal(tooth, expected_tooth) and (not (tooth & lumen).any())
    sp = np.asarray(img.GetSpacing())[::-1]
    expected = K.independent_faces(tooth, lumen, sp)
    keys = [tuple(p) + (int(a), int(s)) for p, a, s in zip(faces['p'], faces['axis'], faces['sign'])]
    assert set(keys) == set(expected) and len(keys) == len(set(keys))
    partners = np.array([expected[k] for k in keys]).reshape(-1, 3)
    np.testing.assert_array_equal(partners, faces['lum'])
    profile = S.section_profile_stl(cl['tck'], img, lumen)
    cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cl['dP'], axis=0), axis=1))]
    a0 = float(np.interp(cl['u0'], cl['uu'], cumulative))
    s = (profile['a'] - a0) * (-1 if cl['flip'] else 1)
    ca, cr = [X.compression_one(s, profile[key], r['zone']) for key in ('area', 'ratio')]
    for key, val in [('area', ca), ('ratio', cr)]:
        np.testing.assert_allclose(val['value'], independent_compression(s, profile[key], r['zone']), rtol=1e-10, atol=1e-08)
    surface = V.Surface(*S.lumen_mesh(lumen, img))
    full_s, points, tangents = V.sample(cl, 0.05)
    counts, containment = V.classify(surface, lumen, img, full_s, points, r['zone'], bool(keys))
    deflection_covered = bool(cl['s_lo'] <= -8 and cl['s_hi'] >= 8)
    search_covered = bool(cl['s_lo'] <= r['zone'][0] - 5 and cl['s_hi'] >= r['zone'][1] + 5)
    regions = V.regions(s, r['zone'], bool(keys))
    values = dict(d_min_mm=minimum_distance(tooth, lumen, sp)[0], contact_area_mm2=r['contact_area_mesh'], stenosis_pct=ca['value'], flattening_pct=cr['value'], deflection_deg=r['deflect_deg'] if deflection_covered else np.nan)
    flags = []
    if not deflection_covered:
        flags.append('deflection_window_incomplete')
    if not search_covered:
        flags.append('compression_search_window_incomplete')
    for name, result in [('stenosis', ca), ('flattening', cr)]:
        if not result['baseline_valid']:
            flags.append(name + '_reference_unavailable')
    if cr['baseline_valid'] and cr['baseline_max'] > 1 + 1e-10:
        flags.append('flattening_reference_exceeds_one')
    if counts['full_outside_mesh'] or counts['full_outside_voxel']:
        flags.append('centerline_outside_lumen')
    work = regions['work']
    if (~np.isfinite(profile['area']) & work).any() or (~np.isfinite(profile['ratio']) & work).any():
        flags.append('invalid_section_in_work_window')
    if (~profile['contains'] & work).any():
        flags.append('section_does_not_contain_centerline')
    np.savez_compressed(folder / 'geometry.npz', s=full_s, points=points, tangents=tangents, Pt=r['P_t'], Pc=r['P_c'], zone=r['zone'], knots=cl['tck'][0], coefficients=cl['tck'][1], degree=cl['tck'][2], section_s=s, section_a=profile['a'], section_points=profile['cs'], section_area=profile['area'], section_ratio=profile['ratio'], section_contains=profile['contains'], face_p=faces['p'], face_lumen=faces['lum'], face_axis=faces['axis'], face_sign=faces['sign'], voxel_inside=containment['voxel_inside'], mesh_outside=containment['mesh_outside'])
    result = dict(**values, all_five_finite=bool(np.isfinite(list(values.values())).all()), flags=flags, independent_faces_match=True, independent_compression_match=True, lumen_mesh_closed=surface.closed, exact_tooth_subtraction=True, final_tooth_components=components(tooth), selected_lumen_components=components(r['comp']), contact_faces=len(keys), contact_zone_mm=r['zone'], s_lo_mm=cl['s_lo'], s_hi_mm=cl['s_hi'], deflection_window_covered=deflection_covered, compression_search_covered=search_covered, stenosis=ca, flattening=cr, containment=counts, section_count=len(s), missing_area_sections_work=int((~np.isfinite(profile['area']) & work).sum()), missing_ratio_sections_work=int((~np.isfinite(profile['ratio']) & work).sum()))
    return (result, tooth)
