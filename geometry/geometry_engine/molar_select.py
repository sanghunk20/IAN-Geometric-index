"""Largest 26-connected component of a binary mask."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
_CONN26 = np.ones((3, 3, 3), dtype=bool)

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
