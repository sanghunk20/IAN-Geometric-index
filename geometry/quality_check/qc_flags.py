"""Quality-control flags that decide whether the masks allow the five measurements and the index."""


import numpy as np
from scipy import ndimage
from measurements.stenosis_flattening import BASE_MM, SEARCH_MM
from measurements.deflection import DEFL_WIN


# Recorded in `flags` but not treated as a quality-check failure (same rule as in the study).
INFORMATIONAL = {'compression_search_window_incomplete'}

REASONS = {
    'deflection_window_incomplete': (
        'The canal centerline does not extend 8 mm on both sides of the reference point, so deflection cannot '
        'be measured. The canal mask may be discontinuous or too short around the third molar.'),
    'stenosis_reference_unavailable': (
        'Too few canal cross-sections in the reference segments (5-10 mm beyond each end of the contact segment) '
        'to obtain the expected cross-sectional area.'),
    'flattening_reference_unavailable': (
        'Too few canal cross-sections in the reference segments (5-10 mm beyond each end of the contact segment) '
        'to obtain the expected minor-to-major axis ratio.'),
    'flattening_reference_exceeds_one': 'The expected minor-to-major axis ratio exceeds 1 in the search segment.',
    'invalid_section_in_work_window': 'Some canal cross-sections around the third molar could not be calculated.',
    'section_does_not_contain_centerline': (
        'Some canal cross-sections around the third molar do not contain the centerline.'),
}

REQUEST = ('Please check the segmentation masks of the third molar and the mandibular canal (in particular, '
           'whether the canal mask is continuous around the third molar), correct them if necessary, and run '
           'the measurement again.')


def qc_flags(cl, zone, s, profile, stenosis, flattening, has_contact):
    """Flags from the measurement windows and the canal cross-sections.

    The canal component that touches (or is closest to) the third molar must extend far enough along the
    centerline: 8 mm on both sides of the reference point for deflection, and into the reference segments
    5-10 mm beyond each end of the contact segment for stenosis and flattening. A discontinuous or too short
    canal mask around the third molar therefore produces flags.
    Returns the flags, the window coverage, and the positions used for the cross-section checks.
    """
    deflection_covered = bool(cl['s_lo'] <= -8 and cl['s_hi'] >= 8)
    search_covered = bool(cl['s_lo'] <= zone[0] - 5 and cl['s_hi'] >= zone[1] + 5)
    flags = []
    if not deflection_covered:
        flags.append('deflection_window_incomplete')
    if not search_covered:
        flags.append('compression_search_window_incomplete')
    for name, result in [('stenosis', stenosis), ('flattening', flattening)]:
        if not result['baseline_valid']:
            flags.append(name + '_reference_unavailable')
    if flattening['baseline_valid'] and flattening['baseline_max'] > 1 + 1e-10:
        flags.append('flattening_reference_exceeds_one')
    work = regions(s, zone, has_contact)['work']
    if (~np.isfinite(profile['area']) & work).any() or (~np.isfinite(profile['ratio']) & work).any():
        flags.append('invalid_section_in_work_window')
    if (~profile['contains'] & work).any():
        flags.append('section_does_not_contain_centerline')
    coverage = dict(deflection_window_covered=deflection_covered, compression_search_covered=search_covered)
    return flags, coverage, work


def quality_check(flags, all_five_finite, error=None):
    """Pass/fail decision and the message returned when the masks need to be checked."""
    failures = [f for f in flags if f not in INFORMATIONAL]
    reasons = [REASONS.get(f, f) for f in failures]
    if error is not None:
        reasons.append(f'The measurement stopped: {error}')
    elif not all_five_finite and not failures:
        reasons.append('Not all five measurements could be calculated.')
    passed = error is None and bool(all_five_finite) and not failures
    message = None if passed else 'Quality check failed; the index was not calculated. ' + REQUEST
    return dict(qc_pass=passed, qc_message=message, qc_reasons=reasons)


def regions(s, zone, has_contact):
    lo, hi = zone
    search = (s >= lo - SEARCH_MM) & (s <= hi + SEARCH_MM)
    base = (s >= lo - BASE_MM[1]) & (s <= lo - BASE_MM[0]) | (s >= hi + BASE_MM[0]) & (s <= hi + BASE_MM[1])
    bend = np.zeros(len(s), bool)
    for a, b in DEFL_WIN:
        bend |= (s >= a) & (s <= b)
    return {'full': np.ones(len(s), bool), 'work': (s >= min(lo - 10, -8)) & (s <= max(hi + 10, 8)), 'used': search | base | bend, 'contact': (s >= lo) & (s <= hi) & has_contact, 'search': search, 'baseline': base, 'deflection': bend}


def components(mask):
    result = dict(voxels=int(mask.sum()))
    for connectivity in (1, 3):
        labels, n = ndimage.label(mask, ndimage.generate_binary_structure(3, connectivity))
        sizes = np.bincount(labels.ravel())[1:]
        result[f'n_{(6 if connectivity == 1 else 26)}'] = n
        result[f'secondary_voxels_{(6 if connectivity == 1 else 26)}'] = int(sizes.sum() - sizes.max(initial=0))
    return result
