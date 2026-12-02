"""Rasterize OSM ways (current + 2018 snapshot, if fetched) to fractional-coverage masks."""
import json
import math
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config
from terravex.rasterize import assign_widths, centerline_raster, coverage_raster, road_polygons_3857

cfg = load_config()
with rasterio.open(DATA / "raw" / "s2_2024_z14.tif") as src:
    transform, shape, crs = src.transform, (src.height, src.width), src.crs
res = transform.a
lat = float(np.mean([cfg["aoi"]["bbox"][1], cfg["aoi"]["bbox"][3]]))
px_ground_m = res * math.cos(math.radians(lat))
print(f"pixel: {res:.3f} m in EPSG:3857 = {px_ground_m:.2f} m on the ground at {lat:.2f}N; grid {shape[1]}x{shape[0]}")

summary = {"pixel_ground_m": px_ground_m, "snapshots": {}}
for name in ("current", "2018"):
    gp = DATA / "interim" / f"osm_{name}.gpkg"
    if not gp.exists():
        print(f"[{name}] no OSM snapshot, skipping"); continue
    g = assign_widths(gpd.read_file(gp), cfg)
    g_utm = g.to_crs("EPSG:32643")
    g["length_m"] = g_utm.length.values
    g3857 = g.to_crs("EPSG:3857")
    polys = road_polygons_3857(g)
    cov = coverage_raster(polys, transform, shape, cfg["supersample"])
    cl = centerline_raster(g3857, transform, shape)
    prof = dict(driver="GTiff", height=shape[0], width=shape[1], count=1, crs=crs, transform=transform, compress="deflate", tiled=True)
    with rasterio.open(DATA / "processed" / f"osm_{name}_coverage.tif", "w", dtype="uint8", **prof) as d:
        d.write((cov * 255).round().astype("uint8"), 1)
    with rasterio.open(DATA / "processed" / f"osm_{name}_centerline.tif", "w", dtype="uint8", **prof) as d:
        d.write(cl, 1)
    g.to_file(DATA / "interim" / f"osm_{name}_widths.gpkg", driver="GPKG")

    rows = {}
    for cls, sub in g.groupby("highway"):
        L = sub["length_m"].values
        w = sub["width_m"].values
        rows[cls] = {
            "ways": int(len(sub)), "length_km": round(float(L.sum() / 1000), 1),
            "width_m_median": round(float(np.median(w)), 1),
            "width_src": {k: round(float((sub["width_src"] == k).mean()), 3) for k in ("width_tag", "lanes_tag", "class_default")},
            # share of road LENGTH narrower than N image pixels (width / ground pixel size)
            "len_frac_lt_0.5px": round(float(L[w / px_ground_m < 0.5].sum() / L.sum()), 3),
            "len_frac_lt_1px": round(float(L[w / px_ground_m < 1.0].sum() / L.sum()), 3),
            "len_frac_lt_1.5px": round(float(L[w / px_ground_m < 1.5].sum() / L.sum()), 3),
        }
    any_px, maj_px, full_px = int((cov > 0).sum()), int((cov >= 0.5).sum()), int((cov >= 0.95).sum())
    summary["snapshots"][name] = {
        "ways": int(len(g)), "length_km": round(float(g["length_m"].sum() / 1000), 1),
        "oneway_ways": int(g["oneway"].isin(["yes", "-1", "true", "1"]).sum()),
        "coverage_px": {"any": any_px, "majority_ge_0.5": maj_px, "full_ge_0.95": full_px},
        "road_area_share_px": round(maj_px / (shape[0] * shape[1]), 4),
        "frac_of_touched_px_that_are_majority_road": round(maj_px / max(any_px, 1), 3),
        "by_class": rows,
    }
    print(name, "ways", len(g), "km", summary["snapshots"][name]["length_km"], "majority px", maj_px, "any px", any_px)

(DATA / "interim" / "rasterize_summary.json").write_text(json.dumps(summary, indent=2))
