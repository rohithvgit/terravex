"""Blank manual-review pack built from the RAW Sentinel-2 composites (2019 + 2024).

Two sampling frames, both drawn ONLY from the held-out TEST blocks so that reviewed windows are
independent of training and threshold selection:

  segmentation/  40 windows (64 px = 640 m) centred on OSM major roads by class, plus windows with no
                 mapped major road. For: is the road visible, is the OSM label aligned, are there
                 unmapped roads. A purposive stratified sample (per-stratum reporting only).
  change/        40 windows (96 px = 960 m), drawn WITHOUT any model, stratified by how much the two
                 years differ radiometrically (high / low activity), with inclusion probabilities saved
                 so estimates can be weighted. For: which road changes between 2019 and 2024 are real.

Nothing is scored here and no reviewer field is pre-filled. Metrics may only be computed from rows a
human has filled in.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config

gee, tr = load_config("gee.yaml"), load_config("train.yaml")
SEED = tr["tiles"]["seed"] + 1
rng = np.random.default_rng(SEED)
S = tr["tiles"]["size_px"]
SEG_WIN, CHG_WIN, SEG_SC, CHG_SC = 64, 96, 6, 5
N_SEG_PER, N_CHG_PER = 8, 20
OUT = ROOT / "reports" / "review_pack_v2"
(OUT / "segmentation").mkdir(parents=True, exist_ok=True)
(OUT / "change").mkdir(parents=True, exist_ok=True)

# ---- data -------------------------------------------------------------------------------------------------------
def read(y):
    with rasterio.open(DATA / "raw" / f"s2raw_{y}_JanMar.tif") as s:
        return s.read().astype(np.float32), s.transform, s.crs
a19, T, crs = read(2019)
a24, _, _ = read(2024)
sc = gee["reflectance_scale"]
r19, r24 = a19[:4] / sc, a24[:4] / sc
H, W = a24.shape[1:]
valid = (a19[4] >= gee["min_valid_obs"]) & (a24[4] >= gee["min_valid_obs"])
with rasterio.open(DATA / "processed" / "label_road_2024grid.tif") as s:
    label = s.read(1)
with rasterio.open(DATA / "processed" / "osm_major_coverage_2024grid.tif") as s:
    cov = s.read(1)
idx = pd.read_csv(DATA / "processed" / "tiles" / "tiles_index.csv")
test = idx[idx.split == "test"]
print(f"{len(test)} test tiles; sampling only inside them", flush=True)

def inside_test(r0, c0, win):
    """window [r0:r0+win, c0:c0+win] lies fully inside ONE test tile"""
    tr_, tc_ = r0 // S, c0 // S
    return (r0 + win - 1) // S == tr_ and (c0 + win - 1) // S == tc_ and ((tr_, tc_) in test_set)
test_set = set(zip(test.r, test.c))
def tile_of(r0, c0):
    return f"r{r0 // S:02d}_c{c0 // S:02d}"
def ok_valid(r0, c0, win):
    return valid[r0:r0 + win, c0:c0 + win].mean() >= 0.95

# ---- display stretch (same for both years, from 2024) ----------------------------------------------------------------
def bounds(bands):
    out = []
    for b in bands:
        lo, hi = np.percentile(r24[b][::6, ::6], [2, 98]); out.append((lo, hi))
    return out
TC_B, NIR_B = (2, 1, 0), (3, 2, 1)       # true colour R=B4 G=B3 B=B2 ; NIR false colour R=B8 G=B4 B=B3
TC_S, NIR_S = bounds(TC_B), bounds(NIR_B)

def render(refl, r0, c0, win, bands, st, scale):
    ch = [np.clip((refl[b][r0:r0 + win, c0:c0 + win] - lo) / (hi - lo + 1e-9), 0, 1) for b, (lo, hi) in zip(bands, st)]
    im = (np.dstack(ch) * 255).astype(np.uint8)
    return cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST).copy()

def caption(im, text):
    cv2.rectangle(im, (0, 0), (im.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(im, text, (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return im

def scalebar(im, scale, m=200):
    L = int(m / 10 * scale); y = im.shape[0] - 10
    cv2.line(im, (8, y), (8 + L, y), (255, 255, 255), 3); cv2.line(im, (8, y), (8 + L, y), (0, 0, 0), 1)
    cv2.putText(im, f"{m} m", (12, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

def contour(im, mask, scale, color=(255, 60, 60)):
    m = cv2.resize(mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cnt, -1, color, 1)

to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
def center_lonlat(r0, c0, win):
    x, y = T @ (c0 + win / 2, r0 + win / 2)
    return to_ll.transform(x, y)

windows = []  # for windows.geojson

# ====================================================================================================================
# 1. segmentation frame
# ====================================================================================================================
g = gpd.read_file(DATA / "interim" / "osm_major_pbf.gpkg").to_crs(crs).reset_index(drop=True)
groups = {"motorway+trunk": ["motorway", "trunk"], "primary": ["primary"], "secondary": ["secondary"], "tertiary": ["tertiary"]}
inv = ~T
picks, taken = [], []  # taken: (r,c) centres for separation
def far_enough(r, c, d=96):
    return all(max(abs(r - a), abs(c - b)) >= d for a, b in taken)

seg_rows, n = [], 0
for name, classes in groups.items():
    sub = g[g.highway.isin(classes)]
    pts_r, pts_c, wid = [], [], []
    for i, geom in zip(sub.index, sub.geometry):
        L = geom.length
        k = max(2, int(L / 40))
        pts = shapely.get_coordinates(shapely.line_interpolate_point(geom, np.linspace(0, L, k)))
        cc = inv.a * pts[:, 0] + inv.b * pts[:, 1] + inv.c
        rr = inv.d * pts[:, 0] + inv.e * pts[:, 1] + inv.f
        pts_r.append(rr); pts_c.append(cc); wid.append(np.full(len(cc), i))
    pr, pc, pw = (np.concatenate(a) for a in (pts_r, pts_c, wid))
    order = rng.permutation(len(pr))
    got = 0
    for j in order:
        if got >= N_SEG_PER:
            break
        r, c = int(pr[j]), int(pc[j])
        r0, c0 = r - SEG_WIN // 2, c - SEG_WIN // 2
        if r0 < 0 or c0 < 0 or r0 + SEG_WIN > H or c0 + SEG_WIN > W:
            continue
        if not inside_test(r0, c0, SEG_WIN) or not ok_valid(r0, c0, SEG_WIN) or not far_enough(r, c):
            continue
        taken.append((r, c)); got += 1; n += 1
        way = g.loc[int(pw[j])]
        loc = f"S{n:02d}"
        a = render(r24, r0, c0, SEG_WIN, TC_B, TC_S, SEG_SC); b = render(r24, r0, c0, SEG_WIN, NIR_B, NIR_S, SEG_SC); d = a.copy()
        contour(d, label[r0:r0 + SEG_WIN, c0:c0 + SEG_WIN] == 1, SEG_SC)
        scalebar(a, SEG_SC)
        lon, lat = center_lonlat(r0, c0, SEG_WIN)
        for im, t in ((a, "2024 true colour"), (b, "2024 NIR false colour"), (d, "2024 true colour + OSM label (red)")):
            caption(im, f"{loc} {t}")
        cv2.imwrite(str(OUT / "segmentation" / f"{loc}.png"), np.hstack([a, b, d])[:, :, ::-1])
        seg_rows.append({"loc_id": loc, "stratum": name, "lon": round(lon, 5), "lat": round(lat, 5), "tile_id": tile_of(r0, c0), "split": "test",
                         "window_m": SEG_WIN * 10, "osm_id": way["osm_id"], "osm_class": way["highway"], "assumed_width_m": round(float(way["width_m"]), 1), "width_src": way["width_src"]})
        windows.append({"id": loc, "frame": "segmentation", "r0": r0, "c0": c0, "win": SEG_WIN})
    print(f"segmentation stratum {name}: {got}/{N_SEG_PER}", flush=True)

# windows with NO mapped major road (candidate unmapped roads / true background)
cands = []
for t in test.itertuples():
    for dr in range(0, S - SEG_WIN + 1, 32):
        for dc in range(0, S - SEG_WIN + 1, 32):
            r0, c0 = t.r * S + dr, t.c * S + dc
            if cov[r0:r0 + SEG_WIN, c0:c0 + SEG_WIN].max() == 0 and ok_valid(r0, c0, SEG_WIN):
                cands.append((r0, c0))
cands = [cands[i] for i in rng.permutation(len(cands))]
got = 0
for r0, c0 in cands:
    if got >= N_SEG_PER:
        break
    r, c = r0 + SEG_WIN // 2, c0 + SEG_WIN // 2
    if not far_enough(r, c):
        continue
    taken.append((r, c)); got += 1; n += 1
    loc = f"S{n:02d}"
    a = render(r24, r0, c0, SEG_WIN, TC_B, TC_S, SEG_SC); b = render(r24, r0, c0, SEG_WIN, NIR_B, NIR_S, SEG_SC); d = a.copy()
    scalebar(a, SEG_SC)
    lon, lat = center_lonlat(r0, c0, SEG_WIN)
    for im, t in ((a, "2024 true colour"), (b, "2024 NIR false colour"), (d, "2024 true colour (no OSM major road here)")):
        caption(im, f"{loc} {t}")
    cv2.imwrite(str(OUT / "segmentation" / f"{loc}.png"), np.hstack([a, b, d])[:, :, ::-1])
    seg_rows.append({"loc_id": loc, "stratum": "no mapped major road", "lon": round(lon, 5), "lat": round(lat, 5), "tile_id": tile_of(r0, c0), "split": "test",
                     "window_m": SEG_WIN * 10, "osm_id": "", "osm_class": "", "assumed_width_m": "", "width_src": ""})
    windows.append({"id": loc, "frame": "segmentation", "r0": r0, "c0": c0, "win": SEG_WIN})
print(f"segmentation stratum no-mapped-major-road: {got}/{N_SEG_PER} (candidates available: {len(cands)})", flush=True)

# ====================================================================================================================
# 2. change-scan frame (model-free, stratified by radiometric activity)
# ====================================================================================================================
med = np.array([np.median((r24[i] - r19[i])[valid]) for i in range(3)])
dvis = np.abs(np.mean([(r24[i] - med[i]) - r19[i] for i in range(3)], axis=0))
grid = []
for t in test.itertuples():
    for dr in (0, 80, 160):
        for dc in (0, 80, 160):
            r0, c0 = t.r * S + dr, t.c * S + dc
            if dr + CHG_WIN <= S and dc + CHG_WIN <= S and ok_valid(r0, c0, CHG_WIN):
                grid.append({"r0": r0, "c0": c0, "activity": float(dvis[r0:r0 + CHG_WIN, c0:c0 + CHG_WIN][valid[r0:r0 + CHG_WIN, c0:c0 + CHG_WIN]].mean())})
# 3x3 offsets of 80 px overlap (96 px windows); keep a non-overlapping subset via greedy separation
grid = [grid[i] for i in rng.permutation(len(grid))]
sel_pop = []
for w_ in grid:
    if all(max(abs(w_["r0"] - p["r0"]), abs(w_["c0"] - p["c0"])) >= CHG_WIN for p in sel_pop):
        sel_pop.append(w_)
act = np.array([p["activity"] for p in sel_pop])
cut = float(np.percentile(act, 75))
high = [p for p in sel_pop if p["activity"] >= cut]; low = [p for p in sel_pop if p["activity"] < cut]
chg_rows, cn = [], 0
pop_meta = {"population_windows": len(sel_pop), "activity_cut_p75": cut, "strata": {}}
for name, pool in (("high_difference", high), ("low_difference", low)):
    take = [pool[i] for i in rng.permutation(len(pool))[:N_CHG_PER]]
    pop_meta["strata"][name] = {"population": len(pool), "sampled": len(take), "inclusion_probability": len(take) / max(len(pool), 1)}
    for p in take:
        cn += 1; loc = f"C{cn:02d}"; r0, c0 = p["r0"], p["c0"]
        tl = render(r19, r0, c0, CHG_WIN, TC_B, TC_S, CHG_SC); tr_ = render(r24, r0, c0, CHG_WIN, TC_B, TC_S, CHG_SC)
        bl = render(r19, r0, c0, CHG_WIN, NIR_B, NIR_S, CHG_SC); br = render(r24, r0, c0, CHG_WIN, NIR_B, NIR_S, CHG_SC)
        scalebar(tl, CHG_SC, 200)
        for im, t in ((tl, "2019 true colour"), (tr_, "2024 true colour"), (bl, "2019 NIR false colour"), (br, "2024 NIR false colour")):
            caption(im, f"{loc} {t}")
        cv2.imwrite(str(OUT / "change" / f"{loc}.png"), np.vstack([np.hstack([tl, tr_]), np.hstack([bl, br])])[:, :, ::-1])
        lon, lat = center_lonlat(r0, c0, CHG_WIN)
        chg_rows.append({"loc_id": loc, "stratum": name, "lon": round(lon, 5), "lat": round(lat, 5), "tile_id": tile_of(r0, c0), "split": "test",
                         "window_m": CHG_WIN * 10, "inclusion_probability": round(len(take) / len(pool), 4)})
        windows.append({"id": loc, "frame": "change", "r0": r0, "c0": c0, "win": CHG_WIN})
    print(f"change stratum {name}: {len(take)}/{len(pool)} windows", flush=True)

# ---- sheets (reviewer columns blank) -----------------------------------------------------------------------------------------------
seg_fill = {"road_visible_2024": "", "osm_label_aligned": "", "offset_px_x": "", "offset_px_y": "",
            "unmapped_major_road_visible": "", "unmapped_minor_road_visible": "", "cloud_shadow_season_artifact": "", "reviewer": "", "notes": ""}
chg_fill = {"change_present": "", "change_type": "", "road_visible_both_years": "", "cloud_shadow_season_artifact": "", "confidence": "", "reviewer": "", "notes": ""}
for fname, rows, fill in (("review_sheet_segmentation.csv", seg_rows, seg_fill), ("review_sheet_change.csv", chg_rows, chg_fill)):
    with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + list(fill.keys()))
        w.writeheader(); w.writerows([{**r, **fill} for r in rows])

# ---- windows for QGIS (optional digitising) ------------------------------------------------------------------------------------------------
polys = [box(*(lambda a, b: (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))(T @ (w_["c0"], w_["r0"]), T @ (w_["c0"] + w_["win"], w_["r0"] + w_["win"]))) for w_ in windows]
gpd.GeoDataFrame([{"id": w_["id"], "frame": w_["frame"]} for w_ in windows], geometry=polys, crs=crs).to_crs("EPSG:4326").to_file(OUT / "windows.geojson", driver="GeoJSON")

meta = {"seed": SEED, "source": "raw Sentinel-2 L2A Jan-Mar composites 2019 + 2024 (s2raw_*.tif)", "sampled_only_from": "test blocks",
        "segmentation": {"windows": len(seg_rows), "window_px": SEG_WIN, "per_stratum_target": N_SEG_PER,
                         "per_stratum_obtained": {k: sum(1 for r in seg_rows if r["stratum"] == k) for k in list(groups) + ["no mapped major road"]},
                         "design": "purposive stratified sample: report per stratum, not as a population estimate"},
        "change": {"windows": len(chg_rows), "window_px": CHG_WIN, **pop_meta, "design": "model-free; stratified by radiometric difference; use inclusion_probability to weight estimates",
                   "median_offset_removed_rgb": [float(x) for x in med]},
        "display": {"tc_stretch_from": "2024 2-98 pct per band, applied to both years", "panels": "true colour R=B4 G=B3 B=B2; NIR false colour R=B8 G=B4 B=B3"},
        "not_pre_filled": True}
(OUT / "pack_meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({"segmentation": meta["segmentation"]["per_stratum_obtained"], "change": pop_meta["strata"]}, indent=1))
print(f"{len(seg_rows)} segmentation + {len(chg_rows)} change windows -> {OUT}")
