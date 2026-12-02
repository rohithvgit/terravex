"""Alignment-tolerant variant of 05.

Each way may shift by up to +/-search px (per way) before scoring; the null copies get
exactly the same freedom, so the comparison stays fair. If detection jumps vs 05, the
low 05 numbers were mostly misalignment; if not, the imagery itself carries little
road contrast at these widths.
"""
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config
from terravex.align import gray_from_rgb, ridge_response, sample_map, sample_way_points

cfg = load_config()
D = cfg["detectability"]
rng = np.random.default_rng(cfg["review"]["seed"])
SEARCH, STEP = 5, 1.0
shifts = np.arange(-SEARCH, SEARCH + 1e-6, STEP)
SX, SY = np.meshgrid(shifts, shifts)
SX, SY = SX.ravel(), SY.ravel()

with rasterio.open(DATA / "raw" / "s2_2024_z14.tif") as s:
    rgb, T = np.moveaxis(s.read(), 0, 2), s.transform
R = ridge_response(gray_from_rgb(rgb))
pxm = T.a * math.cos(math.radians(np.mean([cfg["aoi"]["bbox"][1], cfg["aoi"]["bbox"][3]])))
g = gpd.read_file(DATA / "interim" / "osm_current_widths.gpkg").to_crs("EPSG:3857").reset_index(drop=True)
cols, rows, wid = sample_way_points(g.geometry.values, T)
bounds = np.flatnonzero(np.r_[True, np.diff(wid) != 0, True])
K = D["null_shifts"]
lo, hi = D["null_shift_range_px"]


def best(c, r):
    return max(np.nanmean(sample_map(R, c + dx, r + dy)) for dx, dy in zip(SX, SY))


recs = []
for a, b in zip(bounds[:-1], bounds[1:]):
    k, n = int(wid[a]), b - a
    if n < D["min_way_length_px"]:
        continue
    c, r = cols[a:b], rows[a:b]
    m = best(c, r)
    nulls = []
    for _ in range(K):
        ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(lo + SEARCH, hi + SEARCH)  # keep null clear of the search window
        nulls.append(best(c + rad * np.cos(ang), r + rad * np.sin(ang)))
    nulls = np.array(nulls)
    if np.isfinite(m) and np.isfinite(nulls).all():
        recs.append((k, n, m, nulls.max(), nulls.mean()))

df = pd.DataFrame(recs, columns=["way", "n_px", "m", "null_max", "null_mean"]).join(g[["highway", "width_m"]], on="way")
df["detected"] = df["m"] > df["null_max"]
df["uplift"] = df["m"] / df["null_mean"]


def grp(by):
    return [{by: str(k), "ways": int(len(s)), "detected_frac": round(float(s["detected"].mean()), 3),
             "median_uplift": round(float(s["uplift"].median()), 2)} for k, s in df.groupby(by, observed=True)]


df["width_bin"] = pd.cut(df["width_m"], [0, 4, 6, 8, 10, 14, 100], labels=["<4 m", "4-6 m", "6-8 m", "8-10 m", "10-14 m", ">=14 m"], right=False)
out = {
    "method": f"as 05 but each way (and each null copy) may shift +/-{SEARCH} px before scoring",
    "ways_tested": int(len(df)), "overall_detected_frac": round(float(df["detected"].mean()), 3),
    "nominal_false_positive_rate": round(1 / (K + 1), 3),
    "by_width_bin": grp("width_bin"), "by_class": grp("highway"),
}
(DATA / "interim" / "width_detectability_tolerant.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
