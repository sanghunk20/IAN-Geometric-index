"""Measure the five geometric variables and the index for one side.

Steps: read the masks and check the voxel grid (coordinates/), prepare the final masks
(quality_check/), build the canal centerline (centerline/), calculate the five measurements
(measurements/), run the quality check (quality_check/), and calculate the index (../index/).
If the quality check fails, the index is not calculated and `qc_message` asks for the
segmentation masks to be checked.

In this code the final mandibular canal mask is called `lumen`.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'index'))
sys.path.insert(0, str(HERE))

from coordinates.conversion import crop_to_masks, load_masks, voxel_to_physical  # noqa: E402
from quality_check.mask_preparation import (check_input_masks, final_tooth_mask, largest_cc,  # noqa: E402
                                            lumen_component)
from quality_check.qc_flags import components, qc_flags, quality_check  # noqa: E402
from centerline.arc_length import whole_centerline  # noqa: E402
from measurements.contact import contact_area_mesh, contact_faces, contact_point  # noqa: E402
from measurements.cross_sections import section_profile_stl  # noqa: E402
from measurements.deflection import deflect  # noqa: E402
from measurements.minimum_distance import minimum_distance  # noqa: E402
from measurements.stenosis_flattening import compression_one  # noqa: E402
from score_index import load_parameters, score  # noqa: E402

MEASUREMENTS = ('d_min_mm', 'contact_area_mm2', 'stenosis_pct', 'flattening_pct', 'deflection_deg')


def clean(obj):
    """Convert NumPy values for JSON; non-finite numbers become null."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and (not np.isfinite(obj)):
        return None
    return obj


def measure_side(image, raw_tooth, lumen):
    """Five measurements and quality-control flags for one side.

    image is the SimpleITK image that carries the physical geometry (LPS, axis-aligned); raw_tooth and
    lumen are arrays in (z, y, x) order on exactly its grid. raw_tooth is the third molar mask before the
    canal voxels are subtracted; lumen is the final mandibular canal mask.
    """
    # Final masks (quality_check) on a grid cropped around the two masks (coordinates).
    check_input_masks(raw_tooth, lumen, image)
    raw_tooth = largest_cc(np.asarray(raw_tooth, bool))
    lumen = np.asarray(lumen, bool)
    img, raw_tooth, lumen = crop_to_masks(image, raw_tooth, lumen)
    sp = tuple(float(v) for v in img.GetSpacing()[::-1])
    tooth = final_tooth_mask(raw_tooth, lumen)

    # Contact and reference point (measurements).
    faces = contact_faces(tooth, lumen, sp)
    has_contact = bool(len(faces['gap']))
    P_t, P_c, _ = contact_point(tooth, lumen, img, faces)

    # Centerline on the canal component nearest to the reference point (centerline).
    comp, _ = lumen_component(lumen, P_c, img)
    cl = whole_centerline(comp, img, P_c, P_t)
    if has_contact:
        _, j = cKDTree(cl['dP']).query(voxel_to_physical(faces['lum'], img))
        sv = cl['dS'][j]
        zone = (float(sv.min()), float(sv.max()))
    else:
        zone = (0.0, 0.0)

    # Cross-sections every 0.3 mm, positioned by the centerline coordinate s (measurements).
    profile = section_profile_stl(cl['tck'], img, lumen)
    cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(cl['dP'], axis=0), axis=1))]
    a0 = float(np.interp(cl['u0'], cl['uu'], cumulative))
    s = (profile['a'] - a0) * (-1 if cl['flip'] else 1)
    stenosis, flattening = [compression_one(s, profile[key], zone) for key in ('area', 'ratio')]
    deflection, _ = deflect(cl)

    # Quality-control flags (quality_check).
    flags, coverage, work = qc_flags(cl, zone, s, profile, stenosis, flattening, has_contact)

    values = dict(
        d_min_mm=minimum_distance(tooth, lumen, np.asarray(img.GetSpacing())[::-1]),
        contact_area_mm2=contact_area_mesh(tooth, lumen, sp),
        stenosis_pct=stenosis['value'],
        flattening_pct=flattening['value'],
        deflection_deg=deflection if coverage['deflection_window_covered'] else np.nan)
    return dict(
        **values, all_five_finite=bool(np.isfinite(list(values.values())).all()), flags=flags, **coverage,
        contact=has_contact, contact_faces=len(faces['p']), contact_zone_mm=zone,
        s_lo_mm=cl['s_lo'], s_hi_mm=cl['s_hi'], stenosis=stenosis, flattening=flattening,
        final_tooth_components=components(tooth), selected_lumen_components=components(comp),
        section_count=len(s),
        missing_area_sections_work=int((~np.isfinite(profile['area']) & work).sum()),
        missing_ratio_sections_work=int((~np.isfinite(profile['ratio']) & work).sum()))


def measure(tooth_path, canal_path, tooth_label=1, canal_label=1):
    """Read the two masks of one side and return the five measurements, the quality check, and the index."""
    image, raw_tooth, lumen = load_masks(tooth_path, canal_path, tooth_label, canal_label)
    try:
        result = measure_side(image, raw_tooth, lumen)
        error = None
    except ValueError as exc:
        result = dict.fromkeys(MEASUREMENTS, np.nan)
        result.update(all_five_finite=False, flags=[])
        error = str(exc)
    result.update(quality_check(result['flags'], result['all_five_finite'], error))
    if result['qc_pass']:
        params = load_parameters()
        s = score([result[m['column']] for m in params['measurements']], params)
        result.update(index=float(s['index']), z=float(s['z']), positive=bool(s['positive']))
    else:
        result.update(index=None, z=None, positive=None)
    return clean(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tooth', required=True, help='third molar mask (NIfTI or NRRD), before removing the canal overlap')
    ap.add_argument('--canal', required=True, help='final mandibular canal mask on the same voxel grid')
    ap.add_argument('--tooth-label', type=int, default=1)
    ap.add_argument('--canal-label', type=int, default=1)
    ap.add_argument('--output', help='JSON file to write (must not exist yet)')
    a = ap.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    result = measure(a.tooth, a.canal, a.tooth_label, a.canal_label)
    text = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        with open(a.output, 'x', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)
    if not result['qc_pass']:
        print(result['qc_message'], file=sys.stderr)
        for reason in result['qc_reasons']:
            print('- ' + reason, file=sys.stderr)


if __name__ == '__main__':
    main()
