"""Road SURFACE change indicator (unvalidated proxy) for roads present in BOTH 2019 and 2024.

Idea: when a road is resurfaced or its surface degrades, its reflectance (brightness, near infrared) changes relative to its
surroundings. For every ~300 m segment of a road predicted in both years we measure
    contrast_year = median(road pixels) - median(ring of nearby non-road pixels)      (per year, per band)
    change        = contrast_2024 - contrast_2019
Subtracting the ring removes scene-wide differences (season, atmosphere). Segments whose brightness AND near-infrared change
are both unusual (robust z-score over all segments) with the same sign, and whose surroundings are stable, are flagged.
This is a PROXY from 10 m reflectance. It is NOT validated: no ground truth, it cannot see potholes or cracks, and clouds,
dust, traffic, shadows, adjacent construction and vegetation encroachment can produce the same signal.

Inputs : ml/outputs/v3/roads_predicted.geojson, ml/data/raw/s2raw_{2019,2024}_JanMar.tif (B2,B3,B4,B8,n_obs)
Outputs: ml/outputs/v3/surface_segments.csv (all segments), ml/outputs/v3/surface_candidates.geojson (flagged only)
"""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import Window
from shapely.geometry import LineString, shape
from shapely.ops import substring, transform as shp_transform

ML = Path(__file__).resolve().parents[1]
OUT = ML / "outputs" / "v3"
SEG_M, MIN_SEG_M, MIN_ROAD_PX, MIN_RING_PX, Z_THR = 300.0, 150.0, 25, 60, 2.0

roads = json.loads((OUT / "roads_predicted.geojson").read_text())["features"]
s19 = rasterio.open(ML / "data/raw/s2raw_2019_JanMar.tif")
s24 = rasterio.open(ML / "data/raw/s2raw_2024_JanMar.tif")
assert s19.transform == s24.transform and s19.shape == s24.shape
T, crs = s19.transform, s19.crs
to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
print("bands", s19.count, "crs", crs, flush=True)

segs = []
for f in roads:
    if f["properties"].get("epoch") != "both":
        continue
    ln = shp_transform(to_utm, shape(f["geometry"]))
    if ln.length < MIN_SEG_M:
        continue
    n = max(1, int(round(ln.length / SEG_M)))
    for k in range(n):
        seg = substring(ln, ln.length * k / n, ln.length * (k + 1) / n)
        if seg.length >= MIN_SEG_M * 0.9:
            segs.append((f["properties"]["id"], k, seg))
print(len(segs), "segments", flush=True)


def measure(seg):
    road = seg.buffer(8.0)              # ~ +-8 m: road core incl. positional slack
    core = seg.buffer(15.0)
    ring = seg.buffer(60.0).difference(seg.buffer(35.0))   # clearly outside the road
    minx, miny, maxx, maxy = ring.bounds
    c0, r0 = ~T * (minx, maxy)
    c1, r1 = ~T * (maxx, miny)
    r0, c0 = max(int(r0) - 1, 0), max(int(c0) - 1, 0)
    r1, c1 = min(int(r1) + 2, s19.height), min(int(c1) + 2, s19.width)
    if r1 <= r0 or c1 <= c0:
        return None
    win = Window(c0, r0, c1 - c0, r1 - r0)
    wt = rasterio.windows.transform(win, T)
    shape_hw = (r1 - r0, c1 - c0)
    m_road = ~geometry_mask([seg.buffer(5.0)], shape_hw, wt)   # ~ the road (10 m wide)
    m_ring = ~geometry_mask([ring], shape_hw, wt)
    res = {}
    for yr, src in ((2019, s19), (2024, s24)):
        a = src.read(window=win).astype(np.float32)
        b2, b3, b4, b8 = a[0] / 1e4, a[1] / 1e4, a[2] / 1e4, a[3] / 1e4
        nobs = a[4] if a.shape[0] > 4 else np.full(b2.shape, 99)
        ok = (b2 > 0) & (b8 > 0) & (nobs >= 3)
        bright = (b2 + b3 + b4) / 3
        for name, m in (("road", m_road), ("ring", m_ring)):
            mm = m & ok
            res[f"{name}_n"] = int(mm.sum())
            res[f"{name}_bright_{yr}"] = float(np.median(bright[mm])) if mm.sum() else np.nan
            res[f"{name}_nir_{yr}"] = float(np.median(b8[mm])) if mm.sum() else np.nan
    return res


rows = []
for i, (rid, k, seg) in enumerate(segs):
    r = measure(seg)
    if r is None or r["road_n"] < MIN_ROAD_PX or r["ring_n"] < MIN_RING_PX:
        continue
    d_b = (r["road_bright_2024"] - r["ring_bright_2024"]) - (r["road_bright_2019"] - r["ring_bright_2019"])
    d_n = (r["road_nir_2024"] - r["ring_nir_2024"]) - (r["road_nir_2019"] - r["ring_nir_2019"])
    ring_b = r["ring_bright_2024"] - r["ring_bright_2019"]
    ring_n = r["ring_nir_2024"] - r["ring_nir_2019"]
    ll = shp_transform(to_ll, seg)
    rows.append(dict(road_id=rid, seg=k, length_m=round(seg.length), d_bright=d_b, d_nir=d_n, ring_d_bright=ring_b, ring_d_nir=ring_n,
                     road_px=r["road_n"], ring_px=r["ring_n"], geom=ll))
    if i % 50 == 0:
        print(i, "/", len(segs), flush=True)
print(len(rows), "segments measured", flush=True)
assert rows, "no segments measured"


def rz(x):
    x = np.asarray(x); med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826 or 1e-9
    return (x - med) / mad


zb, zn = rz([r["d_bright"] for r in rows]), rz([r["d_nir"] for r in rows])
zrb, zrn = rz([r["ring_d_bright"] for r in rows]), rz([r["ring_d_nir"] for r in rows])
feats, flagged = [], 0
for r, a, b, c, d in zip(rows, zb, zn, zrb, zrn):
    r.update(z_bright=float(a), z_nir=float(b), z_ring_bright=float(c), z_ring_nir=float(d))
    same_sign = np.sign(a) == np.sign(b)
    stable_surroundings = abs(c) < 2.0 and abs(d) < 2.0
    strong = min(abs(a), abs(b)) >= Z_THR
    r["flag"] = bool(same_sign and strong and stable_surroundings)
    if r["flag"]:
        flagged += 1
        sub = "darker_surface" if a < 0 else "brighter_surface"
        feats.append({"type": "Feature", "geometry": json.loads(json.dumps(r["geom"].__geo_interface__)),
                      "properties": {"id": f"SRF-{flagged:04d}", "type": "surface_change", "subtype": sub,
                                     "name": "Surface reflectance change (unvalidated proxy)",
                                     "length_km": round(r["length_m"] / 1000, 2), "width_m": 10, "area_m2": int(r["length_m"] * 10),
                                     "confidence": round(float(min(1.0, min(abs(a), abs(b)) / 8.0)), 2),
                                     "year_from": 2019, "year_to": 2024, "sample": False, "needs_review": True,
                                     "qa_flags": [], "suspect_flags": ["proxy_not_validated"], "info_flags": [],
                                     "context": {"road_id": r["road_id"], "z_brightness": round(float(a), 2), "z_nir": round(float(b), 2),
                                                 "d_brightness_vs_surroundings": round(r["d_bright"], 4),
                                                 "d_nir_vs_surroundings": round(r["d_nir"], 4)}}})
print(f"flagged {flagged} of {len(rows)} segments ({100 * flagged / len(rows):.1f}%)")
print("darker:", sum(1 for f in feats if f["properties"]["subtype"] == "darker_surface"), "brighter:", sum(1 for f in feats if f["properties"]["subtype"] == "brighter_surface"))
with open(OUT / "surface_segments.csv", "w", newline="") as fh:
    cols = [k for k in rows[0] if k != "geom"]
    w = csv.DictWriter(fh, cols); w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in cols})
(OUT / "surface_candidates.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
print("written", OUT / "surface_candidates.geojson")
