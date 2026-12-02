"""OSM major roads -> 10 m label rasters aligned to the 2024 composite + alignment diagnostics.

Outputs (data/processed/):
  osm_major_coverage_2024grid.tif  fractional road coverage (uint8, 0-255 = 0-1)
  label_road_2024grid.tif          0 background, 1 road, 255 ignore (ambiguous / tunnel / low-obs)
Report: reports/training_data/label_report.json and alignment_checks/*.png

The labels are WEAK: OSM widths are assumed, positions are not verified, and the snapshot is
current (2026) while the imagery is Jan-Mar 2024.
"""
import json
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config
from terravex.align import block_offsets, ridge_response, sample_way_points
from terravex.rasterize import coverage_raster, road_polygons_3857

cfg, gee, tr = load_config(), load_config("gee.yaml"), load_config("train.yaml")
L = tr["labels"]
OUT = ROOT / "reports" / "training_data"
(OUT / "alignment_checks").mkdir(parents=True, exist_ok=True)

with rasterio.open(DATA / "raw" / "s2raw_2024_JanMar.tif") as s:
    arr = s.read().astype(np.float32)
    T, crs, prof = s.transform, s.crs, s.profile
refl = arr[:4] / gee["reflectance_scale"]
nobs = arr[4]
H, W = nobs.shape
px = abs(T.a)

g = gpd.read_file(DATA / "interim" / "osm_major_pbf.gpkg")
tunnel = g["tunnel"].notna() & ~g["tunnel"].isin(["no"])
print(f"{len(g)} ways, {int(tunnel.sum())} tunnel ways (ignored), grid {W}x{H} @ {px:.0f} m", flush=True)

cov = coverage_raster(road_polygons_3857(g[~tunnel], out_crs=str(crs)), T, (H, W), cfg["supersample"])
cov_tun = coverage_raster(road_polygons_3857(g[tunnel], out_crs=str(crs)), T, (H, W), cfg["supersample"]) if tunnel.any() else np.zeros((H, W), np.float32)

pos = cov >= L["positive_coverage"]
amb = (cov > 0) & ~pos if L["ignore_ambiguous"] else np.zeros_like(pos)
ign = amb | (L["ignore_tunnels"] & (cov_tun > 0) & ~pos) | (nobs < L["min_valid_obs"])
label = np.zeros((H, W), np.uint8)
label[pos] = 1
label[ign & ~pos] = L["ignore_value"]

base = dict(driver="GTiff", height=H, width=W, count=1, crs=crs, transform=T, compress="deflate", tiled=True)
with rasterio.open(DATA / "processed" / "osm_major_coverage_2024grid.tif", "w", dtype="uint8", **base) as d:
    d.write((cov * 255).round().astype("uint8"), 1)
with rasterio.open(DATA / "processed" / "label_road_2024grid.tif", "w", dtype="uint8", **base) as d:
    d.write(label, 1)

# ---- label statistics -----------------------------------------------------------------------
gm = g.to_crs(crs)
rep = {
    "grid_px": [W, H], "pixel_m": px,
    "road_px": int(pos.sum()), "road_px_share": float(pos.mean()),
    "ignore_px": int((label == L["ignore_value"]).sum()), "ignore_px_share": float((label == L["ignore_value"]).mean()),
    "coverage_px": {"any": int((cov > 0).sum()), "ge_0.25": int((cov >= 0.25).sum()), "ge_0.5": int((cov >= 0.5).sum()), "ge_0.95": int((cov >= 0.95).sum())},
    "tunnel_ways": int(tunnel.sum()),
    "positive_coverage_threshold": L["positive_coverage"],
    "width_assumption_m": {c: float(g.loc[g.highway == c, "width_m"].median()) for c in g.highway.unique()},
}
# ---- roads too narrow for 10 m imagery (length shares) -----------------------------------------
narrow = {}
for cls, sub in g.groupby("highway"):
    Lm, wm = sub["length_m"].values, sub["width_m"].values
    narrow[cls] = {"ways": int(len(sub)), "length_km": round(float(Lm.sum() / 1000), 1),
                   "len_frac_width_lt_1px": round(float(Lm[wm < px].sum() / Lm.sum()), 3),
                   "len_frac_width_lt_1.5px": round(float(Lm[wm < 1.5 * px].sum() / Lm.sum()), 3)}
rep["narrow_roads_by_class"] = narrow
rep["note_narrow"] = "Widths are assumptions (lanes tag x 3.25 m, else class default). A road narrower than ~1.5 px is unlikely to be separable from its surroundings."

# ---- image <-> label alignment on the COMPLETE major-road set ------------------------------------
# luminance of (R=B4, G=B3, B=B2); x1000 so the 8-bit-era ridge routines behave (see 09_gee_analysis.py)
lum = (0.2126 * refl[2] + 0.7152 * refl[1] + 0.0722 * refl[0]).astype(np.float32) * 1000.0
cols, rows, _ = sample_way_points(gm[~tunnel].geometry.values, T)
A = cfg["alignment"]
blocks = block_offsets(ridge_response(lum), cols, rows, A["block_px"], A["search_px"], A["step_px"], A["min_points_per_block"])
conf = [b for b in blocks if b["peak_z"] >= 5.0]
rep["alignment"] = {
    "blocks_total": len(blocks), "blocks_confident_peak_z_ge_5": len(conf),
    "peak_z_range": [min(b["peak_z"] for b in blocks), max(b["peak_z"] for b in blocks)] if blocks else None,
    "dx_range_px": [min(b["dx_px"] for b in blocks), max(b["dx_px"] for b in blocks)] if blocks else None,
    "dy_range_px": [min(b["dy_px"] for b in blocks), max(b["dy_px"] for b in blocks)] if blocks else None,
    "median_gain_vs_zero": float(np.median([b["gain_vs_zero"] for b in blocks if b["gain_vs_zero"]])) if blocks else None,
    "verdict": "systematic offset established" if len(conf) >= max(3, len(blocks) // 2) else "INCONCLUSIVE: no consistent offset; treat label position as uncertain by several px",
}

# ---- overlay crops for manual alignment review (true colour + NIR false colour) -------------------
def stretch(a):
    lo, hi = np.percentile(a, [2, 98])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
rgb = np.dstack([stretch(refl[2]), stretch(refl[1]), stretch(refl[0])])
nir = np.dstack([stretch(refl[3]), stretch(refl[2]), stretch(refl[1])])
rng = np.random.default_rng(tr["tiles"]["seed"])
ys, xs = np.nonzero(pos)
picks = rng.choice(len(ys), size=min(8, len(ys)), replace=False) if len(ys) else []
S, WIN = 6, 64
n_out = 0
for k, i in enumerate(picks):
    r0, c0 = max(0, ys[i] - WIN // 2), max(0, xs[i] - WIN // 2)
    r0, c0 = min(r0, H - WIN), min(c0, W - WIN)
    panels = []
    for name, base_img, draw in (("true colour", rgb, False), ("NIR false colour", nir, False), ("true colour + label", rgb, True)):
        crop = (base_img[r0:r0 + WIN, c0:c0 + WIN] * 255).astype(np.uint8)
        crop = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST).copy()
        if draw:
            m = cv2.resize((label[r0:r0 + WIN, c0:c0 + WIN] == 1).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
            cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(crop, cnt, -1, (255, 60, 60), 1)
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 16), (0, 0, 0), -1)
        cv2.putText(crop, f"A{k + 1} {name}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(crop)
    cv2.imwrite(str(OUT / "alignment_checks" / f"A{k + 1}.png"), np.hstack(panels)[:, :, ::-1])
    n_out += 1
rep["alignment_review_crops"] = n_out
(OUT / "label_report.json").write_text(json.dumps(rep, indent=2))
print(json.dumps({k: v for k, v in rep.items() if k not in ("narrow_roads_by_class", "width_assumption_m")}, indent=1))
print("narrow:", json.dumps(narrow))
