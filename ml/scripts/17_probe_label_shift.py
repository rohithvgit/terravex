"""Is there a CONSISTENT label-to-image shift? Pooled over many pixels, per split, per class group.

For each group, lift(dx,dy) = mean ridge response at (label pixels shifted by dx,dy) / mean ridge response
over the raster. A real systematic offset would show the same peak in train, val and test and for both
label sets. Also re-checks D2 properly (empty tiles scored as agreement, not 0).
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config
from terravex.align import ridge_response
from terravex.rasterize import coverage_raster, road_polygons_3857

gee, tr = load_config("gee.yaml"), load_config("train.yaml")
S = tr["tiles"]["size_px"]
with rasterio.open(DATA / "raw" / "s2raw_2024_JanMar.tif") as s:
    a = s.read().astype(np.float32); T, crs = s.transform, s.crs
refl = a[:4] / gee["reflectance_scale"]
lum = (0.2126 * refl[2] + 0.7152 * refl[1] + 0.0722 * refl[0]) * 1000.0
feats = {"ridge_luminance": ridge_response(lum), "ridge_NIR": ridge_response(refl[3] * 1000.0)}
H, W = lum.shape
with rasterio.open(DATA / "processed" / "label_road_2024grid.tif") as s:
    y_all = s.read(1)
with rasterio.open(DATA / "processed" / "label_road_mtp_2024grid.tif") as s:
    y_mtp = s.read(1)
v1 = {sp: np.load(DATA / "processed" / "tiles" / f"{sp}.npz", allow_pickle=True) for sp in ("train", "val", "test")}
def pos_coords(sp, ylab):
    ys, xs = [], []
    for tid in v1[sp]["tile_id"]:
        r, c = int(tid[1:3]), int(tid[5:7])
        yy, xx = np.nonzero(ylab[r * S:(r + 1) * S, c * S:(c + 1) * S] == 1)
        ys.append(yy + r * S); xs.append(xx + c * S)
    return np.concatenate(ys), np.concatenate(xs)

rad = 8
res = {}
for lname, ylab in (("all_classes", y_all), ("motorway_trunk_primary", y_mtp)):
    for sp in ("train", "val", "test"):
        ys, xs = pos_coords(sp, ylab)
        for fname, F in feats.items():
            gmean = float(F.mean()); grid = np.zeros((2 * rad + 1, 2 * rad + 1))
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    grid[dy + rad, dx + rad] = F[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)].mean() / gmean
            iy, ix = np.unravel_index(grid.argmax(), grid.shape)
            med = float(np.median(grid)); mad = float(1.4826 * np.median(np.abs(grid - med)) + 1e-9)
            res[f"{lname}/{sp}/{fname}"] = {"n_label_px": int(len(ys)), "best_dx_dy": [int(ix - rad), int(iy - rad)], "lift_best": round(float(grid.max()), 3),
                                            "lift_zero": round(float(grid[rad, rad]), 3), "peak_z": round((float(grid.max()) - med) / mad, 1)}
for k, v in res.items():
    print(f"{k:55s} n={v['n_label_px']:7d}  best(dx,dy)={v['best_dx_dy']}  lift best/zero = {v['lift_best']}/{v['lift_zero']}  peak_z={v['peak_z']}")

# D2 re-check: skip tiles with no road in both
g = gpd.read_file(DATA / "interim" / "osm_major_pbf.gpkg"); tun = g["tunnel"].notna() & ~g["tunnel"].isin(["no"])
polys = road_polygons_3857(g[~tun], out_crs=str(crs)); z = v1["train"]; rng = np.random.default_rng(1); ious = []
for k in rng.choice(len(z["tile_id"]), 40, replace=False):
    tf = Affine(T.a, 0, float(z["x0"][k]), 0, T.e, float(z["y0"][k]))
    mine = coverage_raster(polys, tf, (S, S), 4) >= tr["labels"]["positive_coverage"]; ref = z["y"][k] == 1
    ious.append(1.0 if (not mine.any() and not ref.any()) else float((mine & ref).sum() / (mine | ref).sum()))
d2 = {"tiles": 40, "min": min(ious), "median": float(np.median(ious)), "tiles_with_iou_below_0.99": int(sum(i < 0.99 for i in ious))}
print("D2 (empty tiles scored as agreement):", d2)
(ROOT / "reports" / "training_data" / "shift_probe.json").write_text(json.dumps({"shift_probe": res, "D2_recheck": d2}, indent=2))
