"""Cross-check figures for the change candidates that have NO automatic warning flag.

For each such candidate: true-colour 2019 and 2024 (raw Sentinel-2 composites, the imagery the model used),
the model's road probability for both years, and the candidate outlined in red.
It only plots and organises. It claims no accuracy: a person must fill in the verdict column.

Outputs (ml/reports/crosscheck/):
  <ID>.png                one figure per candidate
  contact_sheet.png       all candidates on one page
  crosscheck_sheet.csv    one row per candidate, blank verdict + notes columns

Usage (from ml/):  python scripts/20_crosscheck_plots.py
"""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Polygon as MplPoly
from rasterio.warp import transform_geom
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape
from shapely.ops import unary_union

ML = Path(__file__).resolve().parents[1]
OUT = ML / "outputs" / "v3"
RAW = ML / "data" / "raw"
DEST = ML / "reports" / "crosscheck_v3"
DEST.mkdir(parents=True, exist_ok=True)
SCALE = 10000.0
MIN_HALF_M = 400.0  # at least 800 m wide view

fc = json.loads((OUT / "changes_polygons.geojson").read_text())
by_id = {}
for f in fc["features"]:
    p = f["properties"]
    if p.get("suspect_flags"):
        continue
    by_id.setdefault(p["id"], []).append(f)
ids = sorted(by_id)
print(f"{len(ids)} candidates without a warning flag", flush=True)

lines_len = {}
lp = OUT / "changes_lines_v1compat.geojson"
if lp.exists():
    for f in json.loads(lp.read_text())["features"]:
        lines_len[f["properties"]["id"]] = f["properties"].get("length_km")

s19 = rasterio.open(RAW / "s2raw_2019_JanMar.tif")
s24 = rasterio.open(RAW / "s2raw_2024_JanMar.tif")
p19 = rasterio.open(ML / "outputs" / "prob_2019_v3.tif")
p24 = rasterio.open(ML / "outputs" / "prob_2024_v3.tif")
assert s19.transform == s24.transform == p19.transform == p24.transform, "grids differ"
T, crs = s19.transform, s19.crs


def rgb(ds, win):
    a = ds.read([3, 2, 1], window=win, boundless=True, fill_value=0).astype("float32") / SCALE
    return np.transpose(a, (1, 2, 0))


rows = []
for cid in ids:
    feats = by_id[cid]
    geoms = [shape(transform_geom("EPSG:4326", crs, f["geometry"])) for f in feats]
    u = unary_union(geoms)
    minx, miny, maxx, maxy = u.bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    half = max(MIN_HALF_M, max(maxx - minx, maxy - miny) / 2 + 250.0)
    half = math.ceil(half / 10) * 10
    win = from_bounds(cx - half, cy - half, cx + half, cy + half, T)
    win = Window(round(win.col_off), round(win.row_off), round(win.width), round(win.height))
    im19, im24 = rgb(s19, win), rgb(s24, win)
    both = np.concatenate([im19.reshape(-1, 3), im24.reshape(-1, 3)])
    hi = max(float(np.percentile(both[both.sum(1) > 0], 99)) if (both.sum(1) > 0).any() else 0.3, 0.05)
    im19, im24 = np.clip(im19 / hi, 0, 1), np.clip(im24 / hi, 0, 1)
    q19 = p19.read(1, window=win, boundless=True, fill_value=0) / 255.0
    q24 = p24.read(1, window=win, boundless=True, fill_value=0) / 255.0

    wt = rasterio.windows.transform(win, T)
    inv = ~wt
    h, w = q19.shape

    def outline(ax):
        for g in geoms:
            polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
            for pg in polys:
                pts = [inv * (x, y) for x, y in pg.exterior.coords]
                ax.add_patch(MplPoly(pts, closed=True, fill=False, ec="red", lw=1.4))

    p = feats[0]["properties"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 9.4))
    panels = [(axs[0, 0], im19, None, "2019 true colour (Sentinel-2)"), (axs[0, 1], im24, None, "2024 true colour (Sentinel-2)"),
              (axs[1, 0], q19, "magma", "Model road probability 2019"), (axs[1, 1], q24, "magma", "Model road probability 2024")]
    for ax, img, cmap, ttl in panels:
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(img, interpolation="nearest")
        outline(ax)
        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        ax.set_title(ttl, fontsize=10); ax.axis("off")
    area = sum(f["properties"]["area_m2"] for f in feats)
    fig.suptitle(f"{cid}  {p['type']}  area {area} m2  model score {p['score_uncalibrated']} (uncalibrated)\n"
                 f"No automatic warning flag. Unreviewed: this does NOT mean it is a real change.   View {int(2 * half)} m wide, 10 m pixels",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fn = f"{cid}.png"
    fig.savefig(DEST / fn, dpi=110)
    plt.close(fig)
    rows.append({"id": cid, "type": p["type"], "parts": len(feats), "area_m2": area, "length_km": lines_len.get(cid, ""),
                 "score_uncalibrated": p["score_uncalibrated"], "osm_major_overlap": p.get("osm_major_overlap"),
                 "image": fn, "verdict": "", "notes": ""})
    print("made", fn, flush=True)

with open(DEST / "crosscheck_sheet.csv", "w", newline="", encoding="utf-8") as fh:
    cols = ["id", "type", "parts", "area_m2", "length_km", "score_uncalibrated", "osm_major_overlap", "image",
            "verdict", "notes"]
    wr = csv.DictWriter(fh, fieldnames=cols)
    wr.writeheader()
    wr.writerows(rows)

# contact sheet
n = len(rows); ncol = 4; nrow = math.ceil(n / ncol)
fig, axs = plt.subplots(nrow, ncol, figsize=(ncol * 4.2, nrow * 4.4))
for ax in np.ravel(axs):
    ax.axis("off")
for ax, r in zip(np.ravel(axs), rows):
    ax.imshow(plt.imread(DEST / r["image"]))
fig.suptitle("Change candidates without a warning flag (unreviewed). Fill the verdict column in crosscheck_sheet.csv", fontsize=12)
fig.tight_layout()
fig.savefig(DEST / "contact_sheet.png", dpi=90)
print("done", n, flush=True)
