"""Smallest road width that is reliably *visible* in 10 m Sentinel-2 composites.

Per OSM way: mean normalised ridge response along the (alignment-corrected)
centerline, compared with the same response at K random displaced copies of the
way (permutation null). A way counts as "detected" if it beats every null copy
(nominal false-positive rate 1/(K+1)). Detection rate by assumed road width then
shows where the imagery stops supporting a road label.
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

with rasterio.open(DATA / "raw" / "s2_2024_z14.tif") as s:
    rgb, T = np.moveaxis(s.read(), 0, 2), s.transform
R = ridge_response(gray_from_rgb(rgb))
pxm = T.a * math.cos(math.radians(np.mean([cfg["aoi"]["bbox"][1], cfg["aoi"]["bbox"][3]])))
off = json.loads((DATA / "interim" / "alignment.json").read_text())["global_offset_2024_px"]
print("applying global OSM->image offset (px):", off)

g = gpd.read_file(DATA / "interim" / "osm_current_widths.gpkg").to_crs("EPSG:3857").reset_index(drop=True)
cols, rows, wid = sample_way_points(g.geometry.values, T)
cols, rows = cols + off[0], rows + off[1]

K = D["null_shifts"]
lo, hi = D["null_shift_range_px"]
ang = rng.uniform(0, 2 * np.pi, (K, len(g)))
rad = rng.uniform(lo, hi, (K, len(g)))

# points are already grouped per way (sample_way_points appends way by way)
bounds = np.flatnonzero(np.r_[True, np.diff(wid) != 0, True])

recs = []
for a, b in zip(bounds[:-1], bounds[1:]):
    k = int(wid[a])
    n = b - a
    if n < D["min_way_length_px"]:
        continue
    c, r = cols[a:b], rows[a:b]
    m = np.nanmean(sample_map(R, c, r))
    nulls = np.array([
        np.nanmean(sample_map(R, c + rad[j, k] * np.cos(ang[j, k]), r + rad[j, k] * np.sin(ang[j, k])))
        for j in range(K)
    ])
    if not np.isfinite(m) or not np.isfinite(nulls).all():
        continue
    recs.append((k, n, m, nulls.max(), nulls.mean(), float(nulls[0] > nulls[1:].max())))

df = pd.DataFrame(recs, columns=["way", "n_px", "mean_R", "null_max", "null_mean", "null_loo_hit"])
df = df.join(g[["highway", "width_m", "width_src"]], on="way")
df["detected"] = df["mean_R"] > df["null_max"]
df["uplift"] = df["mean_R"] / df["null_mean"]

bins = [0, 4, 6, 8, 10, 14, 100]
labels = ["<4 m", "4-6 m", "6-8 m", "8-10 m", "10-14 m", ">=14 m"]
df["width_bin"] = pd.cut(df["width_m"], bins=bins, labels=labels, right=False)


def table(by):
    out = []
    for key, s in df.groupby(by, observed=True):
        L = s["n_px"].values
        out.append({
            by: str(key), "ways": int(len(s)), "length_km": round(float(L.sum() * pxm / 1000), 1),
            "detected_frac": round(float(s["detected"].mean()), 3),
            "detected_frac_length_weighted": round(float((s["detected"] * L).sum() / L.sum()), 3),
            "median_uplift": round(float(s["uplift"].median()), 2),
        })
    return out


by_bin, by_class, by_src = table("width_bin"), table("highway"), table("width_src")
frac_ok = D["reliable_fraction"]
reliable = None
for i, r in enumerate(by_bin):  # smallest bin such that it and every wider bin meet the target
    if all(x["detected_frac_length_weighted"] >= frac_ok for x in by_bin[i:]):
        reliable = r["width_bin"]
        break

out = {
    "method": "permutation null on normalised |LoG| ridge response, 2024 composite, OSM current",
    "pixel_ground_m": pxm, "global_offset_px_applied": off, "null_shifts": K,
    "nominal_false_positive_rate": round(1 / (K + 1), 3),
    "measured_false_positive_rate_leave_one_out": round(float(df["null_loo_hit"].mean()), 3),
    "ways_tested": int(len(df)),
    "overall_detected_frac": round(float(df["detected"].mean()), 3),
    "by_width_bin": by_bin, "by_class": by_class, "by_width_source": by_src,
    "reliable_fraction_target": frac_ok,
    "smallest_reliable_width_bin": reliable,
    "caveat": "Detection means a linear feature is present at the OSM position, not that the road is correctly segmentable. Assumed widths come from OSM tags / class defaults, not field measurement.",
}
(DATA / "interim" / "width_detectability.json").write_text(json.dumps(out, indent=2))
df.to_csv(DATA / "interim" / "way_detectability.csv", index=False)
print(json.dumps({k: out[k] for k in ("ways_tested", "overall_detected_frac", "measured_false_positive_rate_leave_one_out", "smallest_reliable_width_bin")}, indent=1))
for r in by_bin:
    print(r)
