"""Re-run the feasibility tests on the matched raw-band composites (2019 vs 2024, Jan-Mar).

Same methods as the EOX run (04, 04b, 05, 05b) so numbers are comparable. All results
come from data on disk; the OSM input is still the PARTIAL pull (see osm_meta.json).
"""
import json
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config
from terravex.align import block_offsets, phase_offsets, ridge_response, sample_way_points
from terravex.detect import summarize, way_detectability
from terravex.rasterize import centerline_raster, coverage_raster, road_polygons_3857

cfg, gee = load_config(), load_config("gee.yaml")
A, D = cfg["alignment"], cfg["detectability"]
Y0, Y1 = gee["years"]
BANDS = gee["bands"]


def load(year):
    with rasterio.open(DATA / "raw" / f"s2raw_{year}_JanMar.tif") as s:
        arr = s.read().astype(np.float32)
        return arr, s.transform, s.crs
a0, T, crs = load(Y0)
a1, T1, crs1 = load(Y1)
assert T == T1 and crs == crs1 and a0.shape == a1.shape, "composites are not on the same grid"
px = abs(T.a)  # UTM metres = true ground metres
S = gee["reflectance_scale"]
refl0, refl1 = a0[:4] / S, a1[:4] / S
nobs0, nobs1 = a0[4], a1[4]
valid = (nobs0 >= gee["min_valid_obs"]) & (nobs1 >= gee["min_valid_obs"])
lum = lambda r: (0.2126 * r[2] + 0.7152 * r[1] + 0.0722 * r[0]).astype(np.float32)  # R=B4, G=B3, B=B2
g0, g1 = lum(refl0), lum(refl1)
n0, n1 = refl0[3], refl1[3]  # NIR
# Scale reflectance (0-1) to ~0-300 for the ridge/phase-correlation steps. Those routines were written
# for 8-bit data (a +1e-3 normalisation floor, a std<2 block gate); unscaled reflectance made the gate
# skip every block and the floor ~10% of the signal. Sharpness/radiometry below are scale-invariant.
KS = 1000.0
g0k, g1k, n0k, n1k = g0 * KS, g1 * KS, n0 * KS, n1 * KS
out = {"pixel_m": px, "years": [Y0, Y1], "valid_fraction_both_years": float(valid.mean()), "analysis_scale_factor": KS}
print("valid (>= min obs in both years):", round(float(valid.mean()), 3), flush=True)

# ---- OSM (partial) in the raster CRS, widths from 03 ----
g = gpd.read_file(DATA / "interim" / "osm_current_widths.gpkg")
gm = g.to_crs(crs).reset_index(drop=True)
major = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
polys = road_polygons_3857(g, out_crs=str(crs))
cov = coverage_raster(polys, T, g0.shape, cfg["supersample"])
road = cov >= 0.5

# ---- 1. sharpness (same statistic as EOX 04b) ----
def sharp(img):
    c = img[1000:3048, 1000:3048]
    P = np.abs(np.fft.fftshift(np.fft.fft2(c - c.mean()))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(2048)), np.fft.fftshift(np.fft.fftfreq(2048)), indexing="ij")
    r = np.hypot(fx, fy)
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    return {"laplacian_variance_over_signal_variance": float(lap.var() / (img.var() + 1e-12)),
            "energy_share_above_0.25cyc_px": float(P[r > 0.25].sum() / P.sum())}
sh0, sh1 = sharp(g0), sharp(g1)
out["sharpness"] = {str(Y0): sh0, str(Y1): sh1,
                    "laplacian_ratio_later_over_earlier": sh1["laplacian_variance_over_signal_variance"] / sh0["laplacian_variance_over_signal_variance"],
                    "note": "Laplacian variance is normalised by image variance so a pure contrast difference does not count as sharpness."}
print("sharpness", out["sharpness"], flush=True)

# ---- 2. radiometry + naive differencing noise floor ----
med = np.array([np.median((refl1[i] - refl0[i])[valid]) for i in range(4)])
iqr = lambda x: np.subtract(*np.percentile(x[valid], [75, 25]))
scale = np.array([iqr(refl1[i]) / (iqr(refl0[i]) + 1e-9) for i in range(4)])
vis0, vis1 = refl0[:3].mean(0), refl1[:3].mean(0)
raw_d = np.abs(vis1 - vis0)
adj_d = np.abs(np.mean([(refl1[i] - med[i]) / scale[i] - refl0[i] for i in range(3)], axis=0))  # offset + spread matched
out["radiometry"] = {
    "median_shift_later_minus_earlier_per_band": dict(zip(BANDS, map(float, med))),
    "iqr_ratio_later_over_earlier_per_band": dict(zip(BANDS, map(float, scale))),
    "naive_diff_visible_mean": {"gt_0.03": float((raw_d[valid] > 0.03).mean()), "gt_0.05": float((raw_d[valid] > 0.05).mean())},
    "after_offset_and_spread_matching": {"gt_0.03": float((adj_d[valid] > 0.03).mean()), "gt_0.05": float((adj_d[valid] > 0.05).mean())},
    "road_pixels_after_matching_gt_0.03": float((adj_d[valid & road] > 0.03).mean()) if (valid & road).any() else None,
    "note": "Fractions mix real change with residual season/atmosphere differences and registration error: an UPPER BOUND on naive-differencing false alarms, not an error rate. Reflectance units (0-1).",
}
print("radiometry", out["radiometry"], flush=True)

# ---- 3. epoch registration ----
def reg(a, b, name):
    pc = [p for p in phase_offsets(a, b, A["phase_corr_block_px"]) if p["response"] > 0.05]
    if not pc:
        return {"note": f"{name}: no block with phase-correlation response > 0.05"}
    dx = np.array([p["dx_px"] for p in pc]); dy = np.array([p["dy_px"] for p in pc])
    return {"blocks_used": len(pc), "dx_px_median": float(np.median(dx)), "dy_px_median": float(np.median(dy)),
            "dx_px_p5_p95": [float(np.percentile(dx, 5)), float(np.percentile(dx, 95))],
            "dy_px_p5_p95": [float(np.percentile(dy, 5)), float(np.percentile(dy, 95))],
            "median_response": float(np.median([p["response"] for p in pc])),
            "abs_shift_m_p95": float(np.percentile(np.hypot(dx, dy), 95) * px)}
out["epoch_registration"] = {"luminance": reg(g0k, g1k, "luminance"), "nir": reg(n0k, n1k, "nir")}
print("registration", out["epoch_registration"], flush=True)

# ---- 4. OSM -> image offset ----
cols, rows, _ = sample_way_points(gm[gm["highway"].isin(major)].geometry.values, T)
def offs(img):
    bl = block_offsets(ridge_response(img), cols, rows, A["block_px"], A["search_px"], A["step_px"], A["min_points_per_block"])
    ok = [b for b in bl if b["peak_z"] >= 5.0]
    r = {"blocks_total": len(bl), "blocks_confident_peak_z_ge_5": len(ok),
         "peak_z_range": [min(b["peak_z"] for b in bl), max(b["peak_z"] for b in bl)] if bl else None,
         "dx_range_px": [min(b["dx_px"] for b in bl), max(b["dx_px"] for b in bl)] if bl else None,
         "dy_range_px": [min(b["dy_px"] for b in bl), max(b["dy_px"] for b in bl)] if bl else None,
         "median_gain_vs_zero": float(np.median([b["gain_vs_zero"] for b in bl if b["gain_vs_zero"]])) if bl else None}
    if ok:
        r.update(dx_px_median=float(np.median([b["dx_px"] for b in ok])), dy_px_median=float(np.median([b["dy_px"] for b in ok])))
    return r, bl
o0, b0 = offs(g0k); o1, b1 = offs(g1k); o1n, _ = offs(n1k)
out["osm_offset"] = {f"{Y0}_luminance": o0, f"{Y1}_luminance": o1, f"{Y1}_nir": o1n}
(DATA / "interim" / "gee_alignment_blocks.json").write_text(json.dumps({str(Y0): b0, str(Y1): b1}))
print("osm offset", out["osm_offset"], flush=True)

# ---- 5. detectability (strict + tolerant) ----
geoms, widths, classes = gm.geometry.values, gm["width_m"].values, gm["highway"].values
det = {}
for name, img in ((f"{Y1}_luminance", g1k), (f"{Y0}_luminance", g0k), (f"{Y1}_nir", n1k)):
    R = ridge_response(img)
    for mode, srch in (("strict", 0.0), ("tolerant_pm5px", 5.0)):
        df = way_detectability(R, geoms, widths, classes, T, px, D["null_shifts"], D["null_shift_range_px"], D["min_way_length_px"], search=srch)
        det[f"{name}/{mode}"] = summarize(df, D["null_shifts"], px, D["reliable_fraction"])
        print("detect", name, mode, det[f"{name}/{mode}"]["overall_detected_frac"], flush=True)
out["detectability"] = det
(DATA / "interim" / "gee_analysis.json").write_text(json.dumps(out, indent=2))
print("saved gee_analysis.json")
