# IAN-Geometric-index

Code for the five geometric measurements and the geometric index described in

> **Geometric Index for Inferior Alveolar Nerve Injury after Mandibular Third Molar Extraction**

The index summarizes, as a single continuous score, how closely a mandibular third molar
approaches the mandibular canal and how much the canal is deformed around it on cone-beam
computed tomography (CBCT). This repository is provided so that readers and reviewers can
inspect exactly how the measurements and the index were calculated.

## Study workflow

1. **Morphological patterns (NMF).** In the development set (87 patients with inferior
   alveolar nerve (IAN) injury on one side; 174 sides including the uninjured contralateral
   sides), aligned binary masks of the third molar and the mandibular canal were decomposed with
   non-negative matrix factorization (NMF). Component weights were compared between injured and
   uninjured sides of the same patient. On the injured side, contact between the third molar and
   the canal and focal compression and deflection of the adjacent canal were prominent; on the
   uninjured side, the canal cross-section and course were relatively uniform.
2. **Five geometric measurements.** These patterns were quantified on each side as minimum
   distance, contact area, stenosis, flattening, and deflection.
3. **Index.** The five measurements were standardized and combined with principal component
   analysis (PCA). The first principal component (PC1; 65.1% of the variance) was converted to
   the index, and a cutoff of 0.54 was set. The index and cutoff were then fixed and applied to an
   internal test set and an external test set.

This repository contains steps 2 and 3. The NMF analysis (step 1) and the segmentation of the
CBCT images are not included.

## Repository contents

```
geometry/
  measure_variables.py        runs all steps for one side and returns the results
  quality_check/
    mask_preparation.py       input checks, largest third molar component, canal overlap removal,
                              canal component used for the centerline
    qc_flags.py               quality-control flags and the message returned when masks need checking
  coordinates/
    conversion.py             reading the masks, voxel grid checks, voxel index <-> mm conversion
  centerline/
    minimum_cost_path.py      path through the canal mask (before smoothing)
    canal_guard.py            tests that keep the centerline inside the canal
    smooth_centerline.py      smooth (C1) centerline inside the canal
    arc_length.py             position s along the centerline (0 at the reference point)
  measurements/
    minimum_distance.py       minimum distance
    contact.py                contact faces, contact area, reference point
    cross_sections.py         canal cross-sections: area and minor-to-major axis ratio
    stenosis_flattening.py    stenosis and flattening
    deflection.py             deflection
    mesh.py                   marching-cubes meshes and triangle areas
index/
  score_index.py              index from the five measurements
  index_parameters.json       fixed parameters (full precision) and cutoff
examples/
  synthetic_example.csv       synthetic input (not patient data)
  synthetic_expected.csv      expected output of score_index.py for that input
```

The `geometry/` folder is organized by processing step:

| Folder or file | Role |
|---|---|
| `measure_variables.py` | Runs all steps for one side and returns the five measurements, the quality check, and the index (calculated with `index/score_index.py`). |
| `quality_check/` | Prepares the final masks: checks that both masks are nonempty and binary, keeps the largest 26-connected component of the third molar, assigns voxels overlapping the canal to the canal, and selects the canal component that touches (or is closest to) the third molar. After the measurements, checks that this canal component extends far enough along the centerline around the third molar and that the cross-sections could be calculated; if not, the index is not calculated and a message asks for the masks to be checked. |
| `coordinates/` | Reads the two masks, reorients them to LPS, checks that they share one axis-aligned voxel grid, crops the grid around the masks, and converts voxel indices to physical (mm) coordinates and back. |
| `centerline/` | Builds the canal centerline: a minimum-cost path through the canal mask, smoothed into a C1 curve that stays inside the canal, and the position s along it (0 at the reference point, positive proximally). |
| `measurements/` | Calculates the five measurements: minimum distance, contact area (with the contact region and reference point), canal cross-sections with stenosis and flattening, and deflection. |

## Installation

Developed with Python 3.11 and the package versions in `requirements.txt`.

```
pip install -r requirements.txt
```

## Input masks

`measure_variables.py` needs two binary masks of one side on the same voxel grid (NIfTI or NRRD):

- the **mandibular third molar** mask, and
- the **mandibular canal** mask.

The masks are expected to be final masks. In the study, the canal was segmented with
DentalSegmentator and the third molar with a tooth segmentation model pretrained on the
ToothFairy2 data (ToothSeg); the canal boundary was refined with Otsu thresholding, and both
masks were reviewed and corrected by an oral and maxillofacial surgeon (see Appendix Methods of
the paper). These steps are not part of this code.

- Give the third molar mask before removing the overlap with the canal. The code keeps the
  largest 26-connected component of the tooth and assigns overlapping voxels to the canal.
- Image directions must be axis-aligned (axis permutations and flips are accepted; oblique
  grids are rejected).
- In the code, the canal mask is called `lumen`.

## Measuring the five variables

```
python geometry/measure_variables.py --tooth third_molar.nii.gz --canal canal.nii.gz --output result.json
```

`--tooth-label` and `--canal-label` select the mask labels (default 1); `--output` is optional
and must be a new file. The results are printed as JSON and contain the five measurements, the
quality check (`qc_pass`, `qc_message`, `qc_reasons`), and, when the quality check
passes, `index`, `z`, and `positive` (index ≥ 0.54). From Python, `measure()` in
`measure_variables.py` returns the same dictionary.

| Measurement | Column | Unit | Definition |
|---|---|---|---|
| Minimum distance | `d_min_mm` | mm | Shortest distance between the third molar voxels and the canal voxels; 0 when they share a face, edge, or vertex |
| Contact area | `contact_area_mm2` | mm² | Area of the third molar surface mesh in contact with the canal |
| Stenosis | `stenosis_pct` | % | Largest reduction of the canal cross-sectional area relative to the value expected from the surrounding canal |
| Flattening | `flattening_pct` | % | Largest reduction of the minor-to-major axis ratio of the canal cross-section relative to its expected value |
| Deflection | `deflection_deg` | degrees | Angle between the mean canal directions 3–8 mm proximal and 3–8 mm distal to the reference point |

Stenosis and flattening are measured on cross-sections cut every 0.3 mm perpendicular to the canal
centerline (median of 5 consecutive sections). Expected values come from reference segments
5–10 mm beyond each end of the contact segment, and the reduction is searched within the contact
segment extended by 5 mm on each side. The full definitions are given in Appendix Methods.

### Quality check

The canal component that touches (or is closest to) the third molar is used for the centerline.
If this component does not extend far enough along the centerline, for example because the canal
mask is discontinuous around the third molar, the measurements cannot be calculated as defined.
The side then fails the quality check when

- the centerline does not extend 8 mm on both sides of the reference point (deflection window),
- the reference segments do not contain enough cross-sections to obtain the expected area or axis ratio,
- the expected axis ratio exceeds 1 in the search segment, or
- canal cross-sections around the third molar cannot be calculated or do not contain the centerline.

The measurement also stops if a mask is empty, no third molar voxels remain after removing the
canal overlap, or a centerline inside the canal cannot be built. In all these cases the index is
not calculated, `qc_message` asks for the third molar and canal masks to be checked and corrected,
and `qc_reasons` lists the reasons.

## Calculating the index

```
python index/score_index.py examples/synthetic_example.csv output.csv
```

For each side, with measurements x_j:

```
u_j   = c_j * (x_j - mean_j) / sd_j
z     = sum_j (v_j * u_j) / s_PC1
Index = exp(z)   if z < 0
        z + 1    if z >= 0          (ELU(z, alpha = 1) + 1)
Positive (predicted IAN injury) if Index >= 0.54
```

| Measurement | c_j | Mean | SD | PC1 coefficient (v_j) |
|---|---:|---:|---:|---:|
| Minimum distance (mm) | −1 | 0.5179 | 1.0485 | 0.3581 |
| Contact area (mm²) | 1 | 10.0594 | 11.2725 | 0.4441 |
| Stenosis (%) | 1 | 24.8511 | 19.2795 | 0.4441 |
| Flattening (%) | 1 | 25.7379 | 19.5708 | 0.5013 |
| Deflection (°) | 1 | 17.1043 | 8.4300 | 0.4754 |

s_PC1 = 1.8043 (standard deviation of the development-set PC1 scores). The table is rounded to 4
decimals for display; `index_parameters.json` stores the full-precision values, which were used to
obtain the results in the paper. Means and SDs are those of the 174 development-set sides (SD with
ddof = 0). Minimum distance is multiplied by −1 so that larger values of all five terms indicate a
third molar closer to the canal or a more deformed canal.

The cutoff was selected in the development set: the 174 sides were divided into 5 folds at the
patient level, each side was scored with parameters estimated from the other 4 folds, and the value
with the maximum Youden's J (sensitivity + specificity − 1) on the pooled scores was chosen (ties
resolved in favor of higher sensitivity). This value (0.5357) was rounded to 0.54, which is the
cutoff used for classification.

Notes:

- The parameters are fixed. Do not re-estimate the means, SDs, PCA coefficients, or cutoff on new data.
- An index of 1 corresponds to the mean of the development set. The index is not a probability of injury.
- Percentages are given as percentage points (for example, 25, not 0.25).

## Data availability

The CBCT images and clinical data analyzed in the study are not publicly available because they
are patient data collected retrospectively without consent for data sharing. This repository
contains no patient images, measurements, or identifiers; the example file is synthetic.

## Citation

Citation information will be added after publication.
