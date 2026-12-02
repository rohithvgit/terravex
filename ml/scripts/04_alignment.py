"""Alignment + registration + resolution + naive-difference noise-floor measurements.

All numbers come from the downloaded EOX imagery and OSM; nothing is assumed.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config
from terravex.align import block_offsets, gray_from_rgb, phase_offsets, ridge_response, sample_way_points

cfg = load_config()
A = cfg["alignment"]


def read_rgb(p):
    with rasterio.open(p) as s:
        return np.moveaxis(s.read(), 0, 2), s.transform


rgb18, T = read_rgb(DATA / "raw" / "s2_2018_z14.tif")
rgb24, _ = read_rgb(DATA / "raw" / "s2_2024_z14.tif")
g18, g24 = gray_from_rgb(rgb18), gray_from_rgb(rgb24)
res = T.a
lat = float(np.mean([cfg["aoi"]["bbox"][1], cfg["aoi"]["bbox"][3]]))
pxm = res * math.cos(math.radians(lat))
out = {"pixel_ground_m": pxm}


def summarize(blocks, min_peak=5.0):
    ok = [b for b in blocks if b["peak_z"] >= min_peak]
    if not ok:
        return {"blocks_total": len(blocks), "blocks_confident": 0}
    dx = np.array([b["dx_px"] for b in ok]); dy = np.array([b["dy_px"] for b in ok])
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
    return {
        "blocks_total": len(blocks), "blocks_confident": len(ok), "peak_z_threshold": min_peak,
        "dx_px_median": float(np.median(dx)), "dy_px_median": float(np.median(dy)),
        "dx_px_mad": mad(dx), "dy_px_mad": mad(dy),
        "dx_m_median": float(np.median(dx) * pxm), "dy_m_median": float(np.median(dy) * pxm),
        "radial_px_p90": float(np.percentile(np.hypot(dx - np.median(dx), dy - np.median(dy)), 90)),
        "median_gain_vs_zero_offset": float(np.median([b["gain_vs_zero"] for b in ok if b["gain_vs_zero"]])),
    }


# --- 1. OSM -> image offsets (major roads only: widest, best-mapped) -----------------
major = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
blocks_by = {}
for name, R_src, snap in (("2024_vs_osm_current", g24, "current"), ("2018_vs_osm_current", g18, "current"), ("2018_vs_osm_2018", g18, "2018")):
    gp = DATA / "interim" / f"osm_{snap}_widths.gpkg"
    if not gp.exists():
        out.setdefault("osm_offset", {})[name] = {"skipped": f"no OSM snapshot '{snap}'"}; continue
    g = gpd.read_file(gp).to_crs("EPSG:3857")
    g = g[g["highway"].isin(major)]
    cols, rows, _ = sample_way_points(g.geometry.values, T)
    R = ridge_response(R_src)
    blocks = block_offsets(R, cols, rows, A["block_px"], A["search_px"], A["step_px"], A["min_points_per_block"])
    blocks_by[name] = blocks
    out.setdefault("osm_offset", {})[name] = summarize(blocks)
    print(name, out["osm_offset"][name])

# --- 2. epoch-to-epoch registration (2018 vs 2024 imagery) -------------------------------
pc = phase_offsets(g18, g24, A["phase_corr_block_px"])
good = [b for b in pc if b["response"] > 0.05]
if good:
    dx = np.array([b["dx_px"] for b in good]); dy = np.array([b["dy_px"] for b in good])
    out["epoch_registration"] = {
        "blocks_total": len(pc), "blocks_with_response_gt_0.05": len(good),
        "dx_px_median": float(np.median(dx)), "dy_px_median": float(np.median(dy)),
        "dx_px_p5_p95": [float(np.percentile(dx, 5)), float(np.percentile(dx, 95))],
        "dy_px_p5_p95": [float(np.percentile(dy, 5)), float(np.percentile(dy, 95))],
        "median_response": float(np.median([b["response"] for b in good])),
        "abs_shift_m_p95": float(np.percentile(np.hypot(dx, dy), 95) * pxm),
    }
else:
    out["epoch_registration"] = {"blocks_total": len(pc), "note": "no block reached phase-correlation response > 0.05"}
print("epoch registration", out["epoch_registration"])

# --- 3. does z15 contain real detail beyond z14? --------------------------------------
def probe(p):
    with rasterio.open(p) as s:
        return gray_from_rgb(np.moveaxis(s.read(), 0, 2))

p14, p15 = probe(DATA / "raw" / "probe_2024_z14.tif"), probe(DATA / "raw" / "probe_2024_z15.tif")
p15_down = cv2.resize(p15, (p14.shape[1], p14.shape[0]), interpolation=cv2.INTER_AREA)
p14_up = cv2.resize(p14, (p15.shape[1], p15.shape[0]), interpolation=cv2.INTER_CUBIC)

def hf_share(img, f0):
    F = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    P = np.abs(F) ** 2
    h, w = img.shape
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)), np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    return float(P[np.hypot(fx, fy) > f0].sum() / P.sum())

mse = float(np.mean((p15_down - p14) ** 2))
out["resolution_probe"] = {
    "corr_downsampled_z15_vs_z14": float(np.corrcoef(p15_down.ravel(), p14.ravel())[0, 1]),
    "rmse_gray_levels": math.sqrt(mse),
    "z15_energy_above_0.25cyc_per_px": hf_share(p15, 0.25),
    "bicubic_upsampled_z14_energy_above_0.25cyc_per_px": hf_share(p14_up, 0.25),
    "z14_energy_above_0.25cyc_per_px": hf_share(p14, 0.25),
    "interpretation_rule": "if z15 HF share ~= bicubic-upsampled z14 HF share, z15 is interpolated and adds no detail",
}
print("resolution probe", out["resolution_probe"])

# --- 4. naive differencing noise floor (NOT a change metric) -------------------------
d = rgb24.astype(np.float32) - rgb18.astype(np.float32)
med = np.median(d.reshape(-1, 3), axis=0)
dn = d - med  # remove the global per-channel radiometric offset
mag = np.abs(dn).mean(axis=2)
road = None
cov_p = DATA / "processed" / "osm_current_coverage.tif"
if cov_p.exists():
    with rasterio.open(cov_p) as s:
        road = s.read(1) >= 128
out["naive_difference"] = {
    "global_median_shift_rgb_2024_minus_2018": [float(x) for x in med],
    "pixels_abs_diff_gt_20_after_offset_removal": float((mag > 20).mean()),
    "pixels_abs_diff_gt_40_after_offset_removal": float((mag > 40).mean()),
    "road_pixels_abs_diff_gt_20": float((mag[road] > 20).mean()) if road is not None else None,
    "note": "Fractions of pixels whose RGB differs between two annual composites. They mix real change, season/composite differences, registration error and JPEG noise, so they are an UPPER BOUND on false alarms for naive differencing, not a measured error rate.",
}
print("naive diff", out["naive_difference"])

# --- 5. global offsets reused by the width test ------------------------------------------
o = out["osm_offset"].get("2024_vs_osm_current", {})
out["global_offset_2024_px"] = [o.get("dx_px_median", 0.0), o.get("dy_px_median", 0.0)] if o.get("blocks_confident") else [0.0, 0.0]
(DATA / "interim" / "alignment.json").write_text(json.dumps(out, indent=2))
(DATA / "interim" / "alignment_blocks.json").write_text(json.dumps(blocks_by))
print("saved")
