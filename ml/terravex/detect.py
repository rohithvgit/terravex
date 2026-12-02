"""Per-way road detectability against a permutation null (shared by the EOX and raw-band runs)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .align import sample_map, sample_way_points

WIDTH_BINS = [0, 4, 6, 8, 10, 14, 100]
WIDTH_LABELS = ["<4 m", "4-6 m", "6-8 m", "8-10 m", "10-14 m", ">=14 m"]


def way_detectability(R, geoms, widths, classes, transform, px_m, K=12, null_range=(8, 14), min_px=8,
                      search=0.0, step=1.0, seed=20260401):
    """Return a per-way DataFrame. search=0 -> strict (zero offset); search>0 -> each way and
    each null copy may shift by up to +/-search px before scoring (alignment-tolerant)."""
    rng = np.random.default_rng(seed)
    cols, rows, wid = sample_way_points(geoms, transform)
    bounds = np.flatnonzero(np.r_[True, np.diff(wid) != 0, True])
    if search > 0:
        sh = np.arange(-search, search + 1e-6, step)
        SX, SY = (a.ravel() for a in np.meshgrid(sh, sh))
        lo, hi = null_range[0] + search, null_range[1] + search  # keep nulls clear of the search window
    else:
        SX = SY = np.zeros(1)
        lo, hi = null_range

    def score(c, r):
        return max(np.nanmean(sample_map(R, c + dx, r + dy)) for dx, dy in zip(SX, SY))

    recs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        k, n = int(wid[a]), b - a
        if n < min_px:
            continue
        c, r = cols[a:b], rows[a:b]
        m = score(c, r)
        nulls = []
        for _ in range(K):
            ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(lo, hi)
            nulls.append(score(c + rad * np.cos(ang), r + rad * np.sin(ang)))
        nulls = np.array(nulls)
        if np.isfinite(m) and np.isfinite(nulls).all():
            recs.append((k, n, m, nulls.max(), nulls.mean()))
    df = pd.DataFrame(recs, columns=["way", "n_px", "m", "null_max", "null_mean"])
    df["highway"] = [classes[i] for i in df["way"]]
    df["width_m"] = [widths[i] for i in df["way"]]
    df["detected"] = df["m"] > df["null_max"]
    df["uplift"] = df["m"] / df["null_mean"]
    df["width_bin"] = pd.cut(df["width_m"], WIDTH_BINS, labels=WIDTH_LABELS, right=False)
    return df


def summarize(df, K=12, px_m=10.0, reliable_fraction=0.8):
    def grp(by):
        out = []
        for key, s in df.groupby(by, observed=True):
            L = s["n_px"].values
            out.append({by: str(key), "ways": int(len(s)), "length_km": round(float(L.sum() * px_m / 1000), 1),
                        "detected_frac": round(float(s["detected"].mean()), 3),
                        "detected_frac_length_weighted": round(float((s["detected"] * L).sum() / L.sum()), 3),
                        "median_uplift": round(float(s["uplift"].median()), 2)})
        return out

    by_bin = grp("width_bin")
    reliable = None
    for i, r in enumerate(by_bin):
        if all(x["detected_frac_length_weighted"] >= reliable_fraction for x in by_bin[i:]):
            reliable = r["width_bin"]
            break
    return {"ways_tested": int(len(df)), "overall_detected_frac": round(float(df["detected"].mean()), 3),
            "nominal_false_positive_rate": round(1 / (K + 1), 3), "by_width_bin": by_bin,
            "by_class": grp("highway"), "smallest_reliable_width_bin": reliable}
