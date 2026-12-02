"""Compare predicted 2019 and 2024 road masks and export new / missing / modified road CANDIDATES.

Inputs: probability rasters for 2019 and 2024 (Colab notebook output, uint8 0-255) and the threshold JSON the
notebook wrote (it holds the validation-chosen threshold and the variant name; no metrics).
Outputs (ml/outputs/, deliberately NOT web/public/ so nothing is overwritten silently):
  changes_polygons.geojson        candidate areas (rich properties, suspect flags)
  changes_lines_v1compat.geojson  centerline candidates in the existing frontend's v1 shape
  change_report.json              counts, flag counts, parameters, limits; no accuracy claims

Memory-lean on purpose (the machine had < 0.5 GB available): probabilities stay uint8, composites are read in
windows, never loaded whole.

Usage:
  python scripts/13_change_detection.py --prob2019 outputs/prob_2019.tif --prob2024 outputs/prob_2024.tif \
         --threshold-json outputs/threshold_v2.json [--reported-test-f1 0.429]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config
from terravex.change import SUSPECT_FLAGS, Params, annotate_flags, detect_changes, to_geo

ap = argparse.ArgumentParser()
ap.add_argument("--prob2019", required=True)
ap.add_argument("--prob2024", required=True)
ap.add_argument("--threshold-json", required=True, help="json with 'threshold' (and optionally 'variant'), written by the notebook")
ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
ap.add_argument("--reported-test-f1", type=float, help="test F1 vs OSM labels as reported by the user from the Colab run; stored as a caveated reference, never as accuracy")
args = ap.parse_args()

gee, tr = load_config("gee.yaml"), load_config("train.yaml")
C = tr["change"]
out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
Y0, Y1 = gee["years"]
raw = {y: DATA / "raw" / f"s2raw_{y}_JanMar.tif" for y in (Y0, Y1)}
SC = float(gee["reflectance_scale"])

def read_prob(p):
    with rasterio.open(p) as s:
        assert s.dtypes[0] == "uint8", f"{p}: expected a uint8 probability raster (0-255)"
        return s.read(1), s.transform, s.crs

p_old, T, crs = read_prob(args.prob2019)
p_new, T2, crs2 = read_prob(args.prob2024)
assert T == T2 and crs == crs2 and p_old.shape == p_new.shape, "probability rasters are not on the same grid"
H, W = p_old.shape
with rasterio.open(raw[Y1]) as s:
    assert s.transform == T and (s.height, s.width) == (H, W), "probability grid differs from the composite grid"

rep = json.loads(Path(args.threshold_json).read_text())
thr = float(rep["threshold"])
variant = rep.get("variant", "unknown")
thr_src = f"validation-chosen threshold from {Path(args.threshold_json).name} (variant {variant})"
prm = Params(thr=thr, p_absent=C["p_absent"], tol_px=C["tolerance_px"], min_px=C["min_component_px"])
print(f"variant {variant}; threshold {thr:.3f}; tolerance {prm.tol_px} px; min component {prm.min_px} px; p_absent {prm.p_absent}", flush=True)

share_old, share_new = float((p_old >= thr * 255).mean()), float((p_new >= thr * 255).mean())
print(f"predicted road share: 2019 {share_old * 100:.2f}%  2024 {share_new * 100:.2f}%  (2024/2019 = {share_new / max(share_old, 1e-9):.2f}x)", flush=True)

# ---- validity from n_obs, read in strips ---------------------------------------------------------------------------------
valid = np.zeros((H, W), bool)
with rasterio.open(raw[Y0]) as s0, rasterio.open(raw[Y1]) as s1:
    for r in range(0, H, 512):
        h = min(512, H - r)
        win = Window(0, r, W, h)
        valid[r:r + h] = (s0.read(5, window=win) >= gee["min_valid_obs"]) & (s1.read(5, window=win) >= gee["min_valid_obs"])

labels, comps = detect_changes(p_old, p_new, valid, prm)
print(f"{len(comps)} candidates before flagging", flush=True)

# ---- sensitivity: how many candidates survive if the YEAR BIAS is removed? (counts only; nothing exported from this) ----------------
hist = np.bincount(p_old.ravel(), minlength=256)[::-1].cumsum()[::-1] / p_old.size      # share of pixels with value >= v
t_match = int(next((v for v in range(256) if hist[v] <= share_new), 255))
prm_m = Params(thr=thr, thr_old=t_match / 255.0, p_absent=C["p_absent"], tol_px=C["tolerance_px"], min_px=C["min_component_px"])
_, comps_m = detect_changes(p_old, p_new, valid, prm_m)
sens = {"threshold_2019_used": round(t_match / 255.0, 3), "threshold_2024_used": round(thr, 3), "predicted_share_2019_after": round(float((p_old >= t_match).mean()), 5),
        "counts": {t: sum(1 for c in comps_m if c["type"] == t) for t in ("new_road", "missing_road", "modified_widening", "modified_narrowing")}}
del comps_m
print(f"sensitivity (2019 threshold lowered to {sens['threshold_2019_used']} so 2019 predicts as much road as 2024): {sens['counts']}", flush=True)

# ---- false-positive heuristics: window reads of the composites + the OSM major-road raster -------------------------------
with rasterio.open(raw[Y0]) as s0, rasterio.open(raw[Y1]) as s1, rasterio.open(DATA / "processed" / "label_road_2024grid.tif") as so:
    def get_ctx(r0, r1, c0, c1):
        win = Window(c0, r0, c1 - c0, r1 - r0)
        a0, a1 = s0.read(window=win).astype(np.float32), s1.read(window=win).astype(np.float32)
        b = lambda a, i: a[i] / SC
        ndvi = lambda a: (b(a, 3) - b(a, 2)) / (b(a, 3) + b(a, 2) + 1e-6)
        ndwi = lambda a: (b(a, 1) - b(a, 3)) / (b(a, 1) + b(a, 3) + 1e-6)
        lum = lambda a: 0.2126 * b(a, 2) + 0.7152 * b(a, 1) + 0.0722 * b(a, 0)
        return {"ndwi0": ndwi(a0), "ndwi1": ndwi(a1), "nir0": b(a0, 3), "nir1": b(a1, 3), "lum0": lum(a0), "lum1": lum(a1), "dndvi": ndvi(a1) - ndvi(a0), "dlum": lum(a1) - lum(a0),
                "nobs_min": np.minimum(a0[4], a1[4]), "osm": so.read(1, window=win) == 1}
    annotate_flags(comps, labels, get_ctx, abs(T.a))

meta_extra = {"model_variant": variant, "threshold": thr, "threshold_source": thr_src, "label_set": "motorway/trunk/primary positives (secondary/tertiary ignored in training)" if "mtp" in variant else "all major classes",
              "predicted_road_share": {str(Y0): round(share_old, 5), str(Y1): round(share_new, 5)},
              "inputs": {"prob_old": Path(args.prob2019).name, "prob_new": Path(args.prob2024).name}}
if args.reported_test_f1 is not None:
    meta_extra["reference"] = {"road_model_vs_osm_test_f1": args.reported_test_f1,
                               "meaning": "agreement between model and OSM weak labels on held-out test tiles; NOT accuracy of the roads, of the changes, or of these candidates",
                               "source": "reported by the user from their Colab run; not computed or verified by the scripts in this repo"}
poly_fc, line_fc, report = to_geo(comps, labels, T, crs, abs(T.a), Y0, Y1, prm, meta_extra)
(out_dir / "changes_polygons.geojson").write_text(json.dumps(poly_fc))
(out_dir / "changes_lines_v1compat.geojson").write_text(json.dumps(line_fc))

# ---- summary: counts and likely false positives -----------------------------------------------------------------------------
types = ("new_road", "missing_road", "modified_widening", "modified_narrowing")
flag_counts = {t: {f: sum(1 for c in comps if c["type"] == t and f in c["suspect_flags"]) for f in SUSPECT_FLAGS} for t in types}
n_by = {t: sum(1 for c in comps if c["type"] == t) for t in types}
n_flagged = {t: sum(1 for c in comps if c["type"] == t and c["suspect_flags"]) for t in types}
report.update(sensitivity_year_share_matched=sens, model_variant=variant, threshold=thr, threshold_source=thr_src, predicted_road_share=meta_extra["predicted_road_share"],
              year_bias_2024_over_2019=round(share_new / max(share_old, 1e-9), 2),
              suspect_flag_counts=flag_counts, candidates_with_any_suspect_flag=n_flagged, candidates_total=n_by,
              candidates_without_suspect_flags={t: n_by[t] - n_flagged[t] for t in types},
              note="Flags are heuristics (see change.py). Unflagged candidates are NOT confirmed. Nothing here is accuracy.")
(out_dir / "change_report.json").write_text(json.dumps(report, indent=2))

print("\n" + "=" * 88 + "\nCANDIDATES (unreviewed model output; no accuracy claimed)\n" + "=" * 88)
print(f"{'type':22s}{'count':>7s}{'km~':>8s}{'any flag':>10s}{'no flag':>9s}   both-yrs  water  cloud  field  not_lin  OSM-2026")
for t in types:
    fc = flag_counts[t]
    print(f"{t:22s}{n_by[t]:7d}{report['km_approx'][t]:8.1f}{n_flagged[t]:10d}{n_by[t] - n_flagged[t]:9d}   {fc['road_like_signal_in_both_years']:8d}  {fc['possible_water_level_change']:5d}  {fc['possible_cloud_haze_or_shadow']:5d}  {fc['possible_field_or_crop_edge']:5d}  {fc['not_linear']:7d}  {fc['osm_2026_shows_road_here']:8d}")
print(f"\nyear bias: 2024 has {share_new / max(share_old, 1e-9):.2f}x the predicted road of 2019, so 'new road' candidates are probably inflated.")
print(f"frontend v1 lines written: {report['frontend_v1_lines']} (narrowing candidates, {n_by['modified_narrowing']}, have no v1 type; they are only in the polygon file)")
print("Flags are untuned heuristics: a flagged candidate needs checking first; an unflagged one is not confirmed.")
