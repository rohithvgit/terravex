"""Tiles v2: OVERLAPPING train tiles + a second label set (motorway/trunk/primary only).

Why: v1 had 169 non-overlapping train tiles (10 optimizer steps per epoch at batch 16), too little
data/steps for a U-Net. Here the train region is cut with stride 128 (windows overlap 50%).

Leak control (unchanged in spirit): a train window must lie entirely inside TRAIN blocks and be at least
256 px (one tile) away from every kept val/test tile. Val and test tiles are IDENTICAL to v1 (same
tile ids), so v1 and v2 results are comparable and evaluation data is still non-overlapping.

Two label sets are stored in every npz:
  y_all  motorway..tertiary (as v1)
  y_mtp  positives = motorway/trunk/primary only; secondary + tertiary pixels are IGNORED (255), not
         background, so the model is not punished for finding them.

Outputs: data/processed/tiles_v2/{train_overlap,val,test}.npz, label_road_mtp_2024grid.tif,
         reports/training_data/tiles_v2_report.json
"""
import json
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config
from terravex.rasterize import coverage_raster, road_polygons_3857

cfg, gee, tr = load_config(), load_config("gee.yaml"), load_config("train.yaml")
L, S = tr["labels"], tr["tiles"]["size_px"]
STRIDE, GUARD = 128, S  # window stride; minimum gap to val/test tiles (px)
OUT = DATA / "processed" / "tiles_v2"
OUT.mkdir(parents=True, exist_ok=True)

with rasterio.open(DATA / "raw" / "s2raw_2024_JanMar.tif") as s:
    arr = s.read()
    T, crs, prof = s.transform, s.crs, s.profile
H, W = arr.shape[1:]
nobs = arr[4]
with rasterio.open(DATA / "processed" / "label_road_2024grid.tif") as s:
    y_all = s.read(1)

# ---- second label set --------------------------------------------------------------------------------------
g = gpd.read_file(DATA / "interim" / "osm_major_pbf.gpkg")
tun = g["tunnel"].notna() & ~g["tunnel"].isin(["no"])
sel = {"mtp": g.highway.isin(["motorway", "trunk", "primary"]) & ~tun, "other": g.highway.isin(["secondary", "tertiary"]) & ~tun, "tun": tun}
cov = {k: coverage_raster(road_polygons_3857(g[m], out_crs=str(crs)), T, (H, W), cfg["supersample"]) for k, m in sel.items()}
pos = cov["mtp"] >= L["positive_coverage"]
ign = ((cov["mtp"] > 0) & ~pos) | ((cov["other"] > 0) & ~pos) | ((cov["tun"] > 0) & ~pos) | (nobs < L["min_valid_obs"])
y_mtp = np.zeros((H, W), np.uint8)
y_mtp[pos] = 1
y_mtp[ign & ~pos] = L["ignore_value"]
with rasterio.open(DATA / "processed" / "label_road_mtp_2024grid.tif", "w", **{**prof, "count": 1, "dtype": "uint8", "compress": "deflate"}) as d:
    d.write(y_mtp, 1)
print(f"mtp positives {int(pos.sum())} px ({pos.mean():.4f}); all-class positives {int((y_all == 1).sum())} px", flush=True)

# ---- masks -----------------------------------------------------------------------------------------------------------
idx = pd.read_csv(DATA / "processed" / "tiles" / "tiles_index.csv")
nr, nc = idx.r.max() + 1, idx.c.max() + 1
block_split = idx[idx.split.isin(["train", "val", "test"])].groupby(["bi", "bj"]).split.agg(lambda s: s.mode()[0])
train_mask = np.zeros((H, W), bool)
eval_mask = np.zeros((H, W), bool)
for t in idx.itertuples():
    sl = (slice(t.r * S, (t.r + 1) * S), slice(t.c * S, (t.c + 1) * S))
    if block_split.get((t.bi, t.bj)) == "train":
        train_mask[sl] = True
    if t.split in ("val", "test"):
        eval_mask[sl] = True
forbid = cv2.dilate(eval_mask.astype(np.uint8), np.ones((2 * (GUARD - 1) + 1, 2 * (GUARD - 1) + 1), np.uint8)) > 0
allowed = train_mask & ~forbid
ii = cv2.integral(allowed.astype(np.uint8))
validpx = nobs >= L["min_valid_obs"]

wins = []
for r0 in range(0, nr * S - S + 1, STRIDE):
    for c0 in range(0, nc * S - S + 1, STRIDE):
        full = ii[r0 + S, c0 + S] - ii[r0, c0 + S] - ii[r0 + S, c0] + ii[r0, c0] == S * S
        if full and validpx[r0:r0 + S, c0:c0 + S].mean() >= tr["tiles"]["min_valid_fraction"]:
            wins.append((r0, c0))
print(f"{len(wins)} overlapping train windows (stride {STRIDE}); v1 had {int((idx.split == 'train').sum())} non-overlapping", flush=True)

# ---- leak check (brute force, independent of how the mask was built) --------------------------------------------------------
ev = idx[idx.split.isin(["val", "test"])]
er0, ec0 = ev.r.values * S, ev.c.values * S
min_gap = 10**9
for r0, c0 in wins:
    gx = np.maximum(ec0 - (c0 + S), c0 - (ec0 + S)); gy = np.maximum(er0 - (r0 + S), r0 - (er0 + S))
    min_gap = min(min_gap, int(np.max(np.stack([gx, gy]), axis=0).min()))
assert min_gap >= GUARD, f"LEAK: a train window is only {min_gap}px from an eval tile"
print(f"leak check passed: minimum gap between any train window and any val/test tile = {min_gap} px (required >= {GUARD})", flush=True)

def cut(coords, ids=None):
    X = np.stack([arr[:4, r:r + S, c:c + S] for r, c in coords])
    ya = np.stack([y_all[r:r + S, c:c + S] for r, c in coords])
    ym = np.stack([y_mtp[r:r + S, c:c + S] for r, c in coords])
    return X, ya, ym

rep = {"stride": STRIDE, "guard_px": GUARD, "min_gap_px_train_to_eval": min_gap, "v1_train_tiles": int((idx.split == "train").sum()), "splits": {}}
for name, coords, ids in (
    ("train_overlap", wins, [f"p{r}_{c}" for r, c in wins]),
    ("val", [(t.r * S, t.c * S) for t in idx[idx.split == "val"].itertuples()], list(idx[idx.split == "val"].tile_id)),
    ("test", [(t.r * S, t.c * S) for t in idx[idx.split == "test"].itertuples()], list(idx[idx.split == "test"].tile_id)),
):
    X, ya, ym = cut(coords)
    np.savez_compressed(OUT / f"{name}.npz", X=X, y_all=ya, y_mtp=ym, tile_id=np.array(ids), r0=np.array([r for r, _ in coords]), c0=np.array([c for _, c in coords]))
    rep["splits"][name] = {"tiles": len(coords),
                           "all": {"road_px": int((ya == 1).sum()), "ignore_px": int((ya == 255).sum()), "road_share_of_labelled": float((ya == 1).sum() / max((ya != 255).sum(), 1))},
                           "mtp": {"road_px": int((ym == 1).sum()), "ignore_px": int((ym == 255).sum()), "road_share_of_labelled": float((ym == 1).sum() / max((ym != 255).sum(), 1))}}
    print(name, rep["splits"][name], flush=True)
rep["note"] = "val/test tiles are identical to v1. Train windows overlap each other by 50% (so are NOT independent samples)."
(ROOT / "reports" / "training_data" / "tiles_v2_report.json").write_text(json.dumps(rep, indent=2))
