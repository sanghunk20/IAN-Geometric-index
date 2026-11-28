"""Final third molar mask and the canal component used for the centerline."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
import concepts as C
LOWER_TEETH = 4
_C26 = np.ones((3, 3, 3), bool)
TOOTH_RULE = 'tf2_minus_lumen'

def tooth_intersection(tf2, dent, label):
    """Alternative tooth mask (intersection with the DentalSegmentator lower-teeth label); not used for the five measurements."""
    return C.largest_cc(C.largest_cc(tf2 == label) & (dent == LOWER_TEETH))

def tooth_mask(tf2, dent, lumen, label, rule=TOOTH_RULE):
    """Final third molar mask: the largest connected component of the tooth label minus the canal voxels.

    Overlapping voxels are assigned to the canal; the canal mask itself is not dilated or smoothed.
    The largest component is not selected again after the subtraction, so all non-overlapping tooth voxels are kept.
    The other rules are used only when selected explicitly.
    """
    if rule == 'intersection':
        return tooth_intersection(tf2, dent, label)
    tooth = C.largest_cc(tf2 == label)
    if rule == 'tf2':
        return tooth
    if rule != TOOTH_RULE:
        raise ValueError(f'Unknown tooth mask rule: {rule}')
    mask = np.asarray(lumen)
    if mask.shape != tooth.shape or not np.all((mask == 0) | (mask == 1)):
        raise ValueError('tooth mask requires a binary processed lumen on the same grid')
    tooth = tooth & ~mask.astype(bool, copy=False)
    if not tooth.any():
        raise ValueError('No tooth remains after lumen-priority subtraction')
    return tooth

def lumen_component(lumen, P_c, img):
    """26-connected component of the canal mask that contains the voxel nearest to P_c, and the number of components.

    The input must be the final binary canal mask. A multi-label segmentation volume is rejected,
    and an empty canal mask is not replaced by another label.
    """
    mask = np.asarray(lumen)
    if mask.ndim != 3 or not np.all((mask == 0) | (mask == 1)):
        raise ValueError('centerline: expected a binary processed-lumen mask')
    mask = mask.astype(bool, copy=False)
    idx = np.argwhere(mask)
    if not len(idx):
        raise ValueError('centerline: processed lumen is empty')
    lab, n = ndimage.label(mask, _C26)
    k = idx[np.argmin(np.linalg.norm(C.phys(idx, img) - P_c, axis=1))]
    return (lab == lab[tuple(k)], int(n))
