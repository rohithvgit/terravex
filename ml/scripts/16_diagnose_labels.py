"""Diagnose why a U-Net scored near chance, WITHOUT training any model.

D1  the v1 npz files (what Colab read) match the rasters they were cut from
D2  tile labels re-derived from the OSM vectors with each tile's OWN georeference match the stored labels
D3  orientation/shift test: is the label better aligned with image linear features under some transform
    (transpose, flips, rotations) or shift than as stored?
D4  normalisation sanity + per-split distribution shift
D5  how separable are label pixels from background with simple per-pixel features (AUC, no fitting)
D6  how much strict F1 can alignment error alone cost a PERFECT detector (self-shift ceiling)
D7  training-budget arithmetic for the v1 notebook
"""
import json
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config
from terravex.align import ridge_response
from terravex.rasterize import coverage_raster, road_polygons_3857

gee, tr = load_config("gee.yaml"), load_config("train.yaml")
S, IGN = tr["tiles"]["size_px"], tr["labels"]["ignore_value"]
rng = np.random.default_rng(1)
out = {}

with rasterio.open(DATA / "raw" / "s2raw_2024_JanMar.tif") as s:
    arr = s.read().astype(np.float32); T, crs = s.transform, s.crs
with rasterio.open(DATA / "processed" / "label_road_2024grid.tif") as s:
    label = s.read(1)
H, W = label.shape
refl = arr[:4] / gee["reflectance_scale"]
lum = (0.2126 * refl[2] + 0.7152 * refl[1] + 0.0722 * refl[0]).astype(np.float32)
nir = refl[3]
v1 = {sp: np.load(DATA / "processed" / "tiles" / f"{sp}.npz", allow_pickle=True) for sp in ("train", "val", "test")}

def parse(tid):  # 'r05_c12' -> (5, 12)
    a, b = tid.split("_"); return int(a[1:]), int(b[1:])

# ---- D1 ----------------------------------------------------------------------------------------------------------------------
d1 = {}
for sp, z in v1.items():
    bad_x = bad_y = bad_geo = 0
    for k, tid in enumerate(z["tile_id"]):
        r, c = parse(tid)
        bad_x += not np.array_equal(z["X"][k], arr[:4, r * S:(r + 1) * S, c * S:(c + 1) * S].astype(np.uint16))
        bad_y += not np.array_equal(z["y"][k], label[r * S:(r + 1) * S, c * S:(c + 1) * S])
        bad_geo += not (abs(z["x0"][k] - (T.c + c * S * T.a)) < 1e-6 and abs(z["y0"][k] - (T.f + r * S * T.e)) < 1e-6)
    d1[sp] = {"tiles": int(len(z["tile_id"])), "image_mismatch": int(bad_x), "label_mismatch": int(bad_y), "georef_mismatch": int(bad_geo)}
out["D1_npz_matches_rasters"] = d1
print("D1", d1, flush=True)

# ---- D2 ----------------------------------------------------------------------------------------------------------------------
g = gpd.read_file(DATA / "interim" / "osm_major_pbf.gpkg")
tun = g["tunnel"].notna() & ~g["tunnel"].isin(["no"])
polys = road_polygons_3857(g[~tun], out_crs=str(crs))
zt = v1["train"]; ious = []
for k in rng.choice(len(zt["tile_id"]), 24, replace=False):
    tf = Affine(T.a, 0, float(zt["x0"][k]), 0, T.e, float(zt["y0"][k]))
    cov = coverage_raster(polys, tf, (S, S), 4)
    mine = cov >= tr["labels"]["positive_coverage"]
    ref = zt["y"][k] == 1
    ious.append(float((mine & ref).sum() / max((mine | ref).sum(), 1)))
out["D2_vector_vs_stored_label_IoU"] = {"tiles": 24, "min": min(ious), "median": float(np.median(ious))}
print("D2", out["D2_vector_vs_stored_label_IoU"], flush=True)

# ---- D3 ----------------------------------------------------------------------------------------------------------------------
Rl = ridge_response(lum * 1000.0)
trn = [parse(t) for t in v1["train"]["tile_id"]]
tfm = {"identity": lambda m: m, "transpose": lambda m: m.T, "flipud": np.flipud, "fliplr": np.fliplr,
       "rot90": lambda m: np.rot90(m, 1), "rot180": lambda m: np.rot90(m, 2), "rot270": lambda m: np.rot90(m, 3)}
acc = {k: [0.0, 0] for k in tfm}; base = [0.0, 0]
for (r, c), y in zip(trn, v1["train"]["y"]):
    Rt = Rl[r * S:(r + 1) * S, c * S:(c + 1) * S]; pos = (y == 1)
    base[0] += float(Rt.sum()); base[1] += Rt.size
    for k, f in tfm.items():
        m = f(pos)
        acc[k][0] += float(Rt[m].sum()); acc[k][1] += int(m.sum())
bmean = base[0] / base[1]
orient = {k: round(a / max(n, 1) / bmean, 4) for k, (a, n) in acc.items()}
out["D3_orientation_lift_mean_ridge_at_label_over_tile_mean"] = orient
# shifts, pooled over train tiles (indexing the full raster)
ys, xs = [], []
for (r, c), y in zip(trn, v1["train"]["y"]):
    yy, xx = np.nonzero(y == 1); ys.append(yy + r * S); xs.append(xx + c * S)
ys, xs = np.concatenate(ys), np.concatenate(xs)
rad = 8; grid = np.zeros((2 * rad + 1, 2 * rad + 1))
gm = float(Rl.mean())
for dy in range(-rad, rad + 1):
    for dx in range(-rad, rad + 1):
        grid[dy + rad, dx + rad] = Rl[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)].mean() / gm
iy, ix = np.unravel_index(grid.argmax(), grid.shape)
out["D3_shift_lift"] = {"lift_at_zero": float(grid[rad, rad]), "best_shift_px(dx,dy)": [int(ix - rad), int(iy - rad)], "lift_at_best": float(grid.max()),
                        "lift_ring_8px_mean": float(np.mean([grid[0, :].mean(), grid[-1, :].mean(), grid[:, 0].mean(), grid[:, -1].mean()]))}
print("D3 orientation", orient, "\nD3 shift", out["D3_shift_lift"], flush=True)

# ---- D4 ----------------------------------------------------------------------------------------------------------------------
norm = json.loads((DATA / "processed" / "norm.json").read_text())
mean = np.array(norm["mean"], np.float32).reshape(1, 4, 1, 1); std = np.array(norm["std"], np.float32).reshape(1, 4, 1, 1)
d4 = {}
for sp, z in v1.items():
    xn = ((z["X"].astype(np.float32) / norm["reflectance_scale"]) - mean) / std
    raw_m = (z["X"].astype(np.float32) / norm["reflectance_scale"]).mean(axis=(0, 2, 3))
    lab = z["y"]
    d4[sp] = {"norm_mean_per_band": [round(float(v), 3) for v in xn.mean(axis=(0, 2, 3))], "norm_std_per_band": [round(float(v), 3) for v in xn.std(axis=(0, 2, 3))],
              "nan_or_inf": int((~np.isfinite(xn)).sum()), "raw_reflectance_mean": [round(float(v), 4) for v in raw_m],
              "road_share_of_labelled": round(float((lab == 1).sum() / max((lab != IGN).sum(), 1)), 4)}
out["D4_normalisation_and_split_shift"] = d4
print("D4", json.dumps(d4), flush=True)

# ---- D5 ----------------------------------------------------------------------------------------------------------------------
ndvi = (nir - refl[2]) / (nir + refl[2] + 1e-6)
mu = cv2.blur(lum, (5, 5)); lstd = np.sqrt(np.maximum(cv2.blur(lum * lum, (5, 5)) - mu * mu, 0))
feats = {"luminance": lum, "NIR": nir, "NDVI": ndvi, "ridge_luminance": Rl, "ridge_NIR": ridge_response(nir * 1000.0), "local_std_5x5": lstd}
v2 = {sp: np.load(DATA / "processed" / "tiles_v2" / f"{sp}.npz", allow_pickle=True) for sp in ("val",)}
def auc_for(tiles, key):
    ids = tiles["tile_id"]; lab = tiles[key]; res = {}
    sel = [(parse(t), l) for t, l in zip(ids, lab)]
    for name, F in feats.items():
        sc, yy = [], []
        for (r, c), l in sel:
            m = l != IGN
            sc.append(F[r * S:(r + 1) * S, c * S:(c + 1) * S][m]); yy.append((l[m] == 1))
        sc, yy = np.concatenate(sc), np.concatenate(yy)
        pi, ni = np.flatnonzero(yy), np.flatnonzero(~yy)
        ni = rng.choice(ni, min(len(ni), 400_000), replace=False); pi = rng.choice(pi, min(len(pi), 100_000), replace=False)
        x = np.concatenate([sc[pi], sc[ni]]); yb = np.r_[np.ones(len(pi)), np.zeros(len(ni))]
        r_ = rankdata(x); n1, n0 = len(pi), len(ni)
        a = (r_[yb == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        res[name] = round(float(a), 3)
    return res
out["D5_univariate_AUC_val(0.5=no signal)"] = {"all_classes": auc_for(v1["val"], "y"), "motorway_trunk_primary": auc_for(v2["val"], "y_mtp")}
print("D5", json.dumps(out["D5_univariate_AUC_val(0.5=no signal)"]), flush=True)

# ---- D6 ----------------------------------------------------------------------------------------------------------------------
def f1(a, b):
    tp = (a & b).sum(); p = tp / max(a.sum(), 1); r = tp / max(b.sum(), 1)
    return float(2 * p * r / max(p + r, 1e-9))
zv = v1["val"]; ceilings = {}
for k in range(0, 5):
    strict, relax = [], []
    for y in zv["y"]:
        pos = y == 1
        sh = np.roll(pos, k, axis=1)                                    # a perfect detector whose output is k px off
        strict.append((np.logical_and(pos, sh).sum(), pos.sum(), sh.sum()))
        d = cv2.dilate(pos.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ds = cv2.dilate(sh.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        relax.append((np.logical_and(sh, d).sum(), sh.sum(), np.logical_and(pos, ds).sum(), pos.sum()))
    tp = sum(a for a, _, _ in strict); P = sum(b for _, b, _ in strict); Q = sum(c for _, _, c in strict)
    pr, rc = tp / max(Q, 1), tp / max(P, 1)
    pr_rel = sum(a for a, _, _, _ in relax) / max(sum(b for _, b, _, _ in relax), 1); rc_rel = sum(c for _, _, c, _ in relax) / max(sum(d for _, _, _, d in relax), 1)
    ceilings[f"shift_{k}px"] = {"strict_F1": round(2 * pr * rc / max(pr + rc, 1e-9), 3), "relaxed_1px_F1": round(2 * pr_rel * rc_rel / max(pr_rel + rc_rel, 1e-9), 3)}
out["D6_F1_ceiling_of_a_PERFECT_detector_that_is_k_px_off_the_label"] = ceilings
print("D6", ceilings, flush=True)

# ---- D7 ----------------------------------------------------------------------------------------------------------------------
n_train, batch = len(v1["train"]["tile_id"]), 16
out["D7_v1_training_budget"] = {"train_tiles": n_train, "batch": batch, "optimizer_steps_per_epoch": n_train // batch, "max_epochs": 60,
                                "max_total_steps": 60 * (n_train // batch), "early_stop_patience_epochs": 12,
                                "steps_if_stopped_at_patience_floor": 13 * (n_train // batch), "checkpoint_rule": "val F1 at fixed threshold 0.5"}
print("D7", out["D7_v1_training_budget"], flush=True)
(ROOT / "reports" / "training_data" / "diagnosis.json").write_text(json.dumps(out, indent=2))
print("saved diagnosis.json")
