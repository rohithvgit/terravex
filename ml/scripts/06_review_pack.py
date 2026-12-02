"""Build a BLANK manual-review pack: ~40 stratified locations, three panels each.

Nothing is scored here and no verdict is pre-filled. A human reviews each crop and
fills review_sheet.csv; a later script computes metrics only from filled rows.
"""
import csv
import math
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, REPORTS, load_config

cfg = load_config()
Rv = cfg["review"]
rng = np.random.default_rng(Rv["seed"])
W = Rv["window_px"]
SC = 5  # upscale for viewing (nearest neighbour, so real pixels stay visible)


def read(p):
    with rasterio.open(p) as s:
        return np.moveaxis(s.read(), 0, 2), s.transform


im18, T = read(DATA / "raw" / "s2_2018_z14.tif")
im24, _ = read(DATA / "raw" / "s2_2024_z14.tif")
with rasterio.open(DATA / "processed" / "osm_current_coverage.tif") as s:
    cov = s.read(1)
g = gpd.read_file(DATA / "interim" / "osm_current_widths.gpkg").to_crs("EPSG:3857").reset_index(drop=True)

strata = [("<6 m", 0, 6), ("6-10 m", 6, 10), ("10-14 m", 10, 14), (">=14 m", 14, 100)]
per = Rv["n_locations"] // len(strata)
inv = ~T
out_dir = REPORTS / "review_pack"
out_dir.mkdir(parents=True, exist_ok=True)
H, Wd = im24.shape[:2]
rows_out, n = [], 0
for name, lo, hi in strata:
    cand = g[(g["width_m"] >= lo) & (g["width_m"] < hi) & (g.length > 400)]
    take = cand.sample(n=min(per * 2, len(cand)), random_state=int(rng.integers(1e9)))  # spare for edge rejects
    got = 0
    for _, r in take.iterrows():
        if got >= per:
            break
        pt = shapely.line_interpolate_point(r.geometry, rng.uniform(0.2, 0.8), normalized=True)
        col, row = inv * (pt.x, pt.y)
        c0, r0 = int(col) - W // 2, int(row) - W // 2
        if c0 < 0 or r0 < 0 or c0 + W > Wd or r0 + W > H:
            continue
        got += 1
        n += 1
        loc = f"L{n:02d}"
        sl = (slice(r0, r0 + W), slice(c0, c0 + W))
        panels = []
        for lab, img, overlay in (("2018", im18, False), ("2024", im24, False), ("2024 + OSM mask", im24, True)):
            p = cv2.resize(img[sl], None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST).copy()
            if overlay:
                m = cv2.resize((cov[sl] >= 128).astype(np.uint8), None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST)
                cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(p, cnt, -1, (255, 60, 60), 1)
            cv2.rectangle(p, (0, 0), (p.shape[1], 18), (0, 0, 0), -1)
            cv2.putText(p, f"{loc} {lab}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(p)
        cv2.imwrite(str(out_dir / f"{loc}.png"), np.hstack(panels)[:, :, ::-1])
        lon = math.degrees(pt.x / 6378137.0)
        lat = math.degrees(2 * math.atan(math.exp(pt.y / 6378137.0)) - math.pi / 2)
        rows_out.append({
            "loc_id": loc, "stratum": name, "lon": round(lon, 5), "lat": round(lat, 5),
            "osm_id": r["osm_id"], "highway": r["highway"],
            "assumed_width_m": round(float(r["width_m"]), 1), "width_src": r["width_src"],
            # ---- reviewer fills the columns below (leave blank if unsure) ----
            "road_visible_2024": "", "road_visible_2018": "", "osm_aligned": "",
            "road_change_2018_2024": "", "cloud_shadow_season_artifact": "", "reviewer": "", "notes": "",
        })

with open(out_dir / "review_sheet.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader()
    w.writerows(rows_out)
print(f"{len(rows_out)} locations -> {out_dir}")
