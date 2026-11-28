"""Preparation and checks of the input masks: largest connected component of the third molar, removal of the canal overlap, and selection of the canal component."""


import numpy as np
from scipy import ndimage
from coordinates.conversion import voxel_to_physical


_CONN26 = np.ones((3, 3, 3), dtype=bool)
_C26 = np.ones((3, 3, 3), bool)


def check_input_masks(tooth, lumen, image):
    """Both masks must be nonempty binary arrays on the image grid."""
    shape = tuple(image.GetSize()[::-1])
    for name, mask in [('third molar', tooth), ('canal', lumen)]:
        mask = np.asarray(mask)
        if mask.shape != shape or not np.isin(mask, [0, 1]).all() or not mask.any():
            raise ValueError(f'The {name} mask must be a nonempty binary mask on the image grid')


def final_tooth_mask(tooth, lumen):
    """Final third molar mask: the largest 26-connected component of the tooth mask minus the canal voxels.

    Overlapping voxels are assigned to the canal; the canal mask itself is not dilated or smoothed.
    The largest component is not selected again after the subtraction, so all non-overlapping tooth
    voxels are kept.
    """
    tooth = largest_cc(np.asarray(tooth, bool))
    mask = np.asarray(lumen)
    if mask.shape != tooth.shape or not np.all((mask == 0) | (mask == 1)):
        raise ValueError('tooth mask requires a binary canal mask on the same grid')
    tooth = tooth & ~mask.astype(bool, copy=False)
    if not tooth.any():
        raise ValueError('No third molar voxels remain after removing the overlap with the canal')
    return tooth


def largest_cc(mask):
    """Keep only the largest 26-connected component (the input is returned unchanged if there is at most one).

    Small fragments separate from the third molar (for example, on the contralateral side or in the maxilla)
    would otherwise enlarge the tooth bounding box and could be used for the distance measurement.
    """
    lab, n = ndimage.label(mask, structure=_CONN26)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())[1:]
    return lab == int(np.argmax(sizes)) + 1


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
    k = idx[np.argmin(np.linalg.norm(voxel_to_physical(idx, img) - P_c, axis=1))]
    return (lab == lab[tuple(k)], int(n))
