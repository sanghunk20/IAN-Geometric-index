"""Stenosis and flattening: largest reduction of the measured value relative to the expected value."""


import numpy as np


SEC_STEP = 0.3
SMOOTH_N = 5
SEARCH_MM = 5.0
BASE_MM = (5.0, 10.0)
BASE_MIN_SEC = 4
BASE_MIN_TOTAL_SEC = 5


def moving_nanmedian(y, n=SMOOTH_N):
    """Moving median of valid neighboring values; positions that could not be computed remain missing."""
    h = n // 2
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        if not np.isfinite(y[i]):
            continue
        w = y[max(i - h, 0):i + h + 1]
        if np.isfinite(w).any():
            out[i] = np.nanmedian(w)
    return out


def compression_one(s, y, zone, search=SEARCH_MM, base=BASE_MM, min_sec=BASE_MIN_SEC, min_total_sec=BASE_MIN_TOTAL_SEC):
    """(1 - min[smoothed y / expected y]) x 100 within the search segment [z0 - 5, z1 + 5].

    Expected values come from reference sections 5-10 mm beyond each end of the contact segment.
    If each side has at least 1 section and the total is at least 5, all reference sections are used in an equally weighted linear regression.
    If one side has no section and the other has at least 4, the median of that side is used. Otherwise NaN.
    Returns dict(value, s_at, sides ('both'/'lo'/'hi'/'none'), n_lo, n_hi, value_const, baseline_method)."""
    o = np.argsort(s)
    s, y = (s[o], y[o])
    ys = moving_nanmedian(y)
    z0, z1 = zone
    ok = np.isfinite(ys)
    lo_b = ok & (s >= z0 - base[1]) & (s <= z0 - base[0])
    hi_b = ok & (s >= z1 + base[0]) & (s <= z1 + base[1])
    srch = ok & (s >= z0 - search) & (s <= z1 + search)
    n_lo, n_hi = (int(lo_b.sum()), int(hi_b.sum()))
    if n_lo >= 1 and n_hi >= 1 and (n_lo + n_hi >= min_total_sec):
        sides, use = ('both', lo_b | hi_b)
    elif n_hi == 0 and n_lo >= min_sec:
        sides, use = ('lo', lo_b)
    elif n_lo == 0 and n_hi >= min_sec:
        sides, use = ('hi', hi_b)
    else:
        sides, use = ('none', np.zeros_like(lo_b))
    method = 'linear_bilateral' if sides == 'both' else 'median_unilateral' if sides != 'none' else 'none'
    res = dict(value=np.nan, s_at=np.nan, sides=sides, n_lo=n_lo, n_hi=n_hi, value_const=np.nan, n_search=int(srch.sum()), baseline_method=method, baseline_min=np.nan, baseline_max=np.nan, baseline_valid=False)
    if sides == 'none' or not srch.any():
        return res
    reference_median = float(np.median(ys[use]))
    trend = np.polyval(np.polyfit(s[use], ys[use], 1), s) if sides == 'both' else np.full(len(s), reference_median)
    res.update(baseline_min=float(np.min(trend[srch])), baseline_max=float(np.max(trend[srch])))
    if not np.isfinite(trend[srch]).all() or np.any(trend[srch] <= 0):
        return res
    res['baseline_valid'] = True
    r = ys[srch] / trend[srch]
    k = int(np.nanargmin(r))
    res.update(value=float((1 - r[k]) * 100), s_at=float(s[srch][k]))
    if np.isfinite(reference_median) and reference_median > 0:
        res['value_const'] = float((1 - np.nanmin(ys[srch] / reference_median)) * 100)
    return res
