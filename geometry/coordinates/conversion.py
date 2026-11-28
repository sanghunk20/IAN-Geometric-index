"""Voxel space of the input masks and conversion between voxel indices and physical (mm) coordinates."""


import numpy as np
import SimpleITK as sitk


def load_masks(tooth_path, canal_path, tooth_label=1, canal_label=1):
    """Read the third molar and canal masks, reorient them to LPS, and check that they share one voxel grid.

    Returns the SimpleITK image that carries the physical geometry (origin, spacing, direction) and the
    two boolean arrays in (z, y, x) order. Axis permutations and flips are handled by the reorientation;
    oblique grids are rejected.
    """
    tooth = sitk.DICOMOrient(sitk.ReadImage(str(tooth_path)), 'LPS')
    canal = sitk.DICOMOrient(sitk.ReadImage(str(canal_path)), 'LPS')
    if tooth.GetSize() != canal.GetSize():
        raise ValueError('Input masks must share a physical voxel grid')
    for field in ['GetOrigin', 'GetSpacing', 'GetDirection']:
        np.testing.assert_allclose(getattr(tooth, field)(), getattr(canal, field)(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.asarray(tooth.GetDirection()).reshape(3, 3), np.eye(3), atol=1e-6, rtol=0)
    return tooth, sitk.GetArrayFromImage(tooth) == tooth_label, sitk.GetArrayFromImage(canal) == canal_label


def crop_to_masks(image, tooth, lumen, pad=4):
    """Crop the image grid and both masks to the bounding box of the two masks plus a margin of 4 voxels."""
    coords = np.argwhere(tooth | lumen)
    lo = np.maximum(coords.min(0) - pad, 0)
    hi = np.minimum(coords.max(0) + pad + 1, tooth.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    cropped = sitk.RegionOfInterest(image, [int(v) for v in (hi - lo)[::-1]], [int(v) for v in lo[::-1]])
    return cropped, tooth[sl], lumen[sl]


def voxel_to_physical(idx_zyx, img):
    """Voxel indices (z, y, x) to physical LPS coordinates (x, y, z)."""
    D = np.array(img.GetDirection()).reshape(3, 3)
    o = np.array(img.GetOrigin())
    sp = np.array(img.GetSpacing())
    ijk = idx_zyx[:, ::-1].astype(float)
    return o + ijk * sp @ D.T


def voxel_to_physical_path(idx_zyx, img):
    """Same conversion as voxel_to_physical, written as in the original minimum-cost path code."""
    xyz = idx_zyx[:, ::-1].astype(float)
    D = np.array(img.GetDirection()).reshape(3, 3)
    sp = np.array(img.GetSpacing())
    og = np.array(img.GetOrigin())
    return og + (D @ (sp * xyz).T).T


def physical_to_voxel(P, img):
    """Physical mm coordinates (P: (..., 3)) to continuous array indices (z, y, x); general direction matrix."""
    D = np.array(img.GetDirection()).reshape(3, 3)
    sp = np.array(img.GetSpacing())
    og = np.array(img.GetOrigin())
    idx_xyz = (np.linalg.inv(D) @ (P.reshape(-1, 3) - og).T).T / sp
    return idx_xyz[:, ::-1].reshape(P.shape)
