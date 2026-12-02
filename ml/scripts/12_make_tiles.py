"""Cut 256x256 tiles from the 2024 composite + label raster and split them by geographic block.

Split unit = a 4x4-tile block (~10 km). Whole blocks go to train / val / test, then train tiles that
touch (8-neighbourhood) a val/test tile are dropped so no train pixel borders an evaluation pixel.
Edge remainder (the part of the raster that does not fill a whole tile) is discarded.

Outputs: data/processed/tiles/{train,val,test}.npz, tiles_index.csv, norm.json,
         reports/training_data/split_report.json, split_map.png
Training uses 2024 imagery only; 2019 is never in these tiles.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, ROOT, load_config

gee, tr = load_config("gee.yaml"), load_config("train.yaml")
Tc, Lc = tr["tiles"], tr["labels"]
S, B = Tc["size_px"], Tc["block_tiles"]
OUT = ROOT / "reports" / "training_data"
OUT.mkdir(parents=True, exist_ok=True)
(DATA / "processed" / "tiles").mkdir(parents=True, exist_ok=True)

with rasterio.open(DATA / "raw" / "s2raw_2024_JanMar.tif") as s:
    arr = s.read()  # (5,H,W) uint16
    T, crs = s.transform, s.crs
with rasterio.open(DATA / "processed" / "label_road_2024grid.tif") as s:
    label = s.read(1)
H, W = label.shape
nr, nc = H // S, W // S
print(f"raster {W}x{H}; {nc}x{nr} whole tiles; discarded edge: {W - nc * S} px wide, {H - nr * S} px high", flush=True)

nobs = arr[4]
valid = nobs >= Lc["min_valid_obs"]
road = label == 1
igno = label == Lc["ignore_value"]

# ---- blocks -> splits -----------------------------------------------------------------------------
br, bc = int(np.ceil(nr / B)), int(np.ceil(nc / B))
def block_stats():
    rows = []
    for i in range(br):
        for j in range(bc):
            sl = (slice(i * B * S, min(nr, (i + 1) * B) * S), slice(j * B * S, min(nc, (j + 1) * B) * S))
            rows.append({"bi": i, "bj": j, "road_px": int(road[sl].sum())})
    return pd.DataFrame(rows)
bs = block_stats()
nb = len(bs)
n_test = max(1, round(nb * Tc["split_fractions"]["test"]))
n_val = max(1, round(nb * Tc["split_fractions"]["val"]))
rng = np.random.default_rng(Tc["seed"])
chosen = None
for _ in range(500):  # deterministic search for an assignment where val and test both contain real road signal
    perm = rng.permutation(nb)
    te, va = perm[:n_test], perm[n_test:n_test + n_val]
    if bs.road_px.values[te].min() >= Tc["min_road_px_val_test_block"] and bs.road_px.values[va].min() >= Tc["min_road_px_val_test_block"]:
        chosen = (te, va); break
if chosen is None:
    raise SystemExit("no block assignment gave every val/test block enough road pixels; lower min_road_px_val_test_block")
bs["split"] = "train"
bs.loc[chosen[0], "split"] = "test"
bs.loc[chosen[1], "split"] = "val"
bsplit = {(r.bi, r.bj): r.split for r in bs.itertuples()}

tiles = []
for r in range(nr):
    for c in range(nc):
        sl = (slice(r * S, (r + 1) * S), slice(c * S, (c + 1) * S))
        tiles.append({"tile_id": f"r{r:02d}_c{c:02d}", "r": r, "c": c, "bi": r // B, "bj": c // B,
                      "split": bsplit[(r // B, c // B)], "road_px": int(road[sl].sum()), "ignore_px": int(igno[sl].sum()),
                      "valid_frac": float(valid[sl].mean())})
df = pd.DataFrame(tiles)

dropped_neighbour = 0
if Tc["drop_train_neighbours_of_eval"]:
    ev = {(a, b) for a, b, s_ in zip(df.r, df.c, df.split) if s_ != "train"}
    def touches(r, c):
        return any((r + dr, c + dc) in ev for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc))
    mask = (df.split == "train") & np.array([touches(a, b) for a, b in zip(df.r, df.c)])
    dropped_neighbour = int(mask.sum())
    df.loc[mask, "split"] = "dropped_neighbour"
    # val picks the threshold and test reports the result, so val tiles bordering a test tile are dropped too
    te_set = {(a, b) for a, b, s_ in zip(df.r, df.c, df.split) if s_ == "test"}
    vmask = (df.split == "val") & np.array([any((a + dr, b + dc) in te_set for dr in (-1, 0, 1) for dc in (-1, 0, 1)) for a, b in zip(df.r, df.c)])
    dropped_val_next_to_test = int(vmask.sum())
    df.loc[vmask, "split"] = "dropped_neighbour"
else:
    dropped_val_next_to_test = 0
low = df.valid_frac < Tc["min_valid_fraction"]
dropped_invalid = int((low & df.split.isin(["train", "val", "test"])).sum())
df.loc[low, "split"] = "dropped_invalid"

# ---- normalisation from TRAIN tiles only (reflectance units) -----------------------------------------
refl = arr[:4].astype(np.float32) / gee["reflectance_scale"]
tm = np.zeros((H, W), bool)
for r_ in df[df.split == "train"].itertuples():
    tm[r_.r * S:(r_.r + 1) * S, r_.c * S:(r_.c + 1) * S] = True
tm &= valid
norm = {"bands": gee["bands"], "mean": [float(refl[i][tm].mean()) for i in range(4)], "std": [float(refl[i][tm].std()) for i in range(4)],
        "computed_on": "train tiles of the 2024 composite only", "unit": "reflectance (0-1)", "reflectance_scale": gee["reflectance_scale"]}
(DATA / "processed" / "norm.json").write_text(json.dumps(norm, indent=2))

# ---- write npz per split -------------------------------------------------------------------------------
report = {"seed": Tc["seed"], "tile_px": S, "block_tiles": B, "blocks": {"total": nb, "train": int((bs.split == "train").sum()), "val": n_val, "test": n_test},
          "dropped_train_tiles_touching_eval": dropped_neighbour, "dropped_val_tiles_touching_test": dropped_val_next_to_test,
          "dropped_low_valid": dropped_invalid,
          "edge_discarded_px": [W - nc * S, H - nr * S], "splits": {}}
for sp in ("train", "val", "test"):
    sub = df[df.split == sp].reset_index(drop=True)
    X = np.stack([arr[:4, r_.r * S:(r_.r + 1) * S, r_.c * S:(r_.c + 1) * S] for r_ in sub.itertuples()]) if len(sub) else np.zeros((0, 4, S, S), np.uint16)
    Y = np.stack([label[r_.r * S:(r_.r + 1) * S, r_.c * S:(r_.c + 1) * S] for r_ in sub.itertuples()]) if len(sub) else np.zeros((0, S, S), np.uint8)
    x0 = np.array([T.c + r_.c * S * T.a for r_ in sub.itertuples()]); y0 = np.array([T.f + r_.r * S * T.e for r_ in sub.itertuples()])
    np.savez_compressed(DATA / "processed" / "tiles" / f"{sp}.npz", X=X, y=Y, tile_id=sub.tile_id.values, x0=x0, y0=y0)
    n_road, n_valid_lab = int((Y == 1).sum()), int((Y != Lc["ignore_value"]).sum())
    report["splits"][sp] = {"tiles": int(len(sub)), "tiles_with_road": int((sub.road_px > 0).sum()), "road_px": n_road,
                            "road_share_of_labelled_px": float(n_road / max(n_valid_lab, 1)), "ignore_px": int((Y == Lc["ignore_value"]).sum())}
df.to_csv(DATA / "processed" / "tiles" / "tiles_index.csv", index=False)
report["crs"], report["origin_ul"] = str(crs), [T.c, T.f]
report["WARNINGS"] = [
    f"val has {report['splits']['val']['tiles']} tiles and test {report['splits']['test']['tiles']}: any metric from them will be noisy",
    "metrics on these splits compare predictions with OSM WEAK labels, not independent ground truth",
    "road pixels are a very small share of all pixels (severe class imbalance)",
]
(OUT / "split_report.json").write_text(json.dumps(report, indent=2))

# ---- map of the split ----------------------------------------------------------------------------------
def stretch(a):
    lo, hi = np.percentile(a, [2, 98]); return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
thumb = np.dstack([stretch(refl[2][::4, ::4]), stretch(refl[1][::4, ::4]), stretch(refl[0][::4, ::4])])
fig, ax = plt.subplots(figsize=(9, 7.5))
ax.imshow(thumb, extent=(0, W, H, 0))
col = {"train": "#3b82f6", "val": "#f59e0b", "test": "#ef4444", "dropped_neighbour": "#888888", "dropped_invalid": "#000000"}
for r_ in df.itertuples():
    ax.add_patch(plt.Rectangle((r_.c * S, r_.r * S), S, S, fill=True, alpha=0.32 if r_.split != "train" else 0.18, color=col[r_.split], lw=0))
for sp, cc in col.items():
    ax.plot([], [], "s", color=cc, label=sp)
ax.legend(loc="lower right", fontsize=8); ax.set_title("Spatial split by 4x4-tile blocks (2024 composite)"); ax.set_xlabel("px (10 m)")
fig.savefig(OUT / "split_map.png", dpi=110, bbox_inches="tight")
print(json.dumps(report, indent=1))
