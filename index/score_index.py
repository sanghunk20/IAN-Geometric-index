"""Calculate the geometric index from the five measurements.

    u_j   = c_j * (x_j - mean_j) / sd_j
    z     = sum_j(v_j * u_j) / s_PC1
    Index = exp(z) if z < 0, otherwise z + 1      (ELU(z, alpha=1) + 1)
    Positive (predicted IAN injury) if Index >= cutoff (0.54)

All parameters are fixed values from the development set (174 sides) and are read from
index_parameters.json. They must not be re-estimated on new data.

Usage:
    python score_index.py input.csv output.csv

The input CSV needs the columns d_min_mm, contact_area_mm2, stenosis_pct, flattening_pct and
deflection_deg (units: mm, mm^2, %, %, degrees; percentages as 25, not 0.25).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

PARAMETERS = Path(__file__).with_name('index_parameters.json')


def load_parameters(path=None):
    return json.loads(Path(path or PARAMETERS).read_text(encoding='utf-8'))


def score(values, params=None):
    """values: array whose last axis holds the five measurements in the order of params['measurements']."""
    params = load_parameters() if params is None else params
    m = params['measurements']
    x = np.asarray(values, dtype=float)
    if x.shape[-1] != len(m) or not np.isfinite(x).all():
        raise ValueError(f'{len(m)} finite measurements are required')
    c = np.array([v['c'] for v in m], dtype=float)
    mean = np.array([v['mean'] for v in m], dtype=float)
    sd = np.array([v['sd'] for v in m], dtype=float)
    coef = np.array([v['pc1_coefficient'] for v in m], dtype=float)
    u = c * (x - mean) / sd
    z = u @ coef / params['s_pc1']
    index = np.where(z < 0, np.exp(np.minimum(z, 0.0)), z + 1.0)
    return dict(z=z, index=index, positive=index >= params['cutoff'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_csv')
    ap.add_argument('output_csv')
    args = ap.parse_args()
    params = load_parameters()
    columns = [v['column'] for v in params['measurements']]
    with open(args.input_csv, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    result = score([[float(r[k]) for k in columns] for r in rows], params)
    for i, r in enumerate(rows):
        r.update(z=float(result['z'][i]), index=float(result['index'][i]), positive=int(result['positive'][i]))
    with open(args.output_csv, 'x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
