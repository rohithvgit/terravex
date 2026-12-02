"""A diagnostic FLOOR: how well does ONE per-pixel feature with ONE threshold agree with the labels?

Not a model and not an accuracy claim: it is agreement with OSM weak labels on validation tiles, used only
to judge whether a neural network is doing worse than a trivial rule (which would indicate a defective
run). The threshold is chosen on TRAIN pixels and applied once to VAL. TEST is never touched here.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config

gee, tr = load_config("gee.yaml"), load_config("train.yaml")
S, IGN = tr["tiles"]["size_px"], tr["labels"]["ignore_value"]
with rasterio.open(DATA / "raw" / "s2raw_2024_JanMar.tif") as s:
    refl = s.read()[:4].astype(np.float32) / gee["reflectance_scale"]
nir = refl[3]; ndvi = (nir - refl[2]) / (nir + refl[2] + 1e-6)
lum = 0.2126 * refl[2] + 0.7152 * refl[1] + 0.0722 * refl[0]
mu = cv2.blur(lum, (5, 5)); lstd = np.sqrt(np.maximum(cv2.blur(lum * lum, (5, 5)) - mu * mu, 0))
feats = {"NIR (low=road)": -nir, "NDVI (low=road)": -ndvi, "local_std_5x5 (high=road)": lstd}
v2 = {sp: np.load(DATA / "processed" / "tiles_v2" / f"{sp}.npz", allow_pickle=True) for sp in ("val",)}
v1 = {sp: np.load(DATA / "processed" / "tiles" / f"{sp}.npz", allow_pickle=True) for sp in ("train", "val")}

def gather(z, key, F):
    sc, yy = [], []
    for tid, l in zip(z["tile_id"], z[key]):
        r, c = int(tid[1:3]), int(tid[5:7])
        m = l != IGN
        sc.append(F[r * S:(r + 1) * S, c * S:(c + 1) * S][m]); yy.append(l[m] == 1)
    return np.concatenate(sc), np.concatenate(yy)

def f1_pr(pred, y):
    tp = (pred & y).sum(); p = tp / max(pred.sum(), 1); r = tp / max(y.sum(), 1)
    return float(2 * p * r / max(p + r, 1e-9)), float(p), float(r)

def relaxed(pred_img, lab_img):
    k = np.ones((3, 3), np.uint8)
    d_lab = cv2.dilate(lab_img.astype(np.uint8), k) > 0; d_pred = cv2.dilate(pred_img.astype(np.uint8), k) > 0
    p = (pred_img & d_lab).sum() / max(pred_img.sum(), 1); r = (lab_img & d_pred).sum() / max(lab_img.sum(), 1)
    return float(2 * p * r / max(p + r, 1e-9))

res = {}
for lname, ztr, zva, key_tr, key_va in (("all_classes", v1["train"], v1["val"], "y", "y"), ("motorway_trunk_primary", None, v2["val"], None, "y_mtp")):
    for fname, F in feats.items():
        # train threshold: use the v1 train tiles with the matching label set
        if lname == "all_classes":
            st, yt = gather(ztr, key_tr, F)
        else:  # mtp train labels live in the v2 npz train_overlap
            zt2 = np.load(DATA / "processed" / "tiles_v2" / "train_overlap.npz", allow_pickle=True)
            sc, yy = [], []
            for l, r0, c0 in zip(zt2["y_mtp"], zt2["r0"], zt2["c0"]):
                m = l != IGN; sc.append(F[r0:r0 + S, c0:c0 + S][m]); yy.append(l[m] == 1)
            st, yt = np.concatenate(sc), np.concatenate(yy)
        qs = np.quantile(st, np.linspace(0.80, 0.9995, 80)); best = max(((f1_pr(st >= q, yt)[0], q) for q in qs))
        sv, yv = gather(zva, key_va, F)
        f1v, pv, rv = f1_pr(sv >= best[1], yv)
        # relaxed F1 on val tiles in image form
        pred_img, lab_img = [], []
        for tid, l in zip(zva["tile_id"], zva[key_va]):
            r, c = int(tid[1:3]), int(tid[5:7]); m = l != IGN
            pi = (F[r * S:(r + 1) * S, c * S:(c + 1) * S] >= best[1]) & m; li = (l == 1)
            pred_img.append(pi); lab_img.append(li)
        rel = float(np.mean([relaxed(a, b) for a, b in zip(pred_img, lab_img) if b.any() or a.any()]))
        base = float(yv.mean()); q_ = float((sv >= best[1]).mean()); chance = 2 * base * q_ / (base + q_)
        res[f"{lname} | {fname}"] = {"threshold_chosen_on_train": round(float(best[1]), 4), "train_F1": round(best[0], 3), "val_F1": round(f1v, 3), "val_precision": round(pv, 3), "val_recall": round(rv, 3),
                                    "val_relaxed_F1_mean_over_tiles": round(rel, 3), "val_base_rate": round(base, 4), "val_chance_F1_same_predicted_share": round(chance, 3)}
        print(f"{lname:24s} {fname:28s} val F1={f1v:.3f} (P={pv:.3f} R={rv:.3f}) relaxed={rel:.3f} | chance at same rate={chance:.3f} | base rate={base:.4f}", flush=True)
(ROOT / "reports" / "training_data" / "baseline_floor.json").write_text(json.dumps({"NOTE": "diagnostic floor vs OSM weak labels on VAL; not accuracy; test untouched", "results": res}, indent=2))
