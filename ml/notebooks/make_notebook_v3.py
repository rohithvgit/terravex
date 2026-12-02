"""Builds train_unet_v3_bothyears_colab.ipynb from train_unet_v2_colab.ipynb (run: python notebooks/make_notebook_v3.py).

v3 targets the YEAR BIAS found in the v2 change detection (the 2024 map had 1.57x the predicted road of 2019, and a first look
at the 19 unflagged 'new road' candidates found most were roads already visible in 2019).
Changes vs v2:
  * trains on BOTH years: every tile position is cut from the 2019 AND the 2024 composite (same OSM labels), so the network
    cannot learn 'this look = 2024'
  * per-year normalisation (each year standardised with its own train mean/std) + small brightness/contrast jitter
  * validation = both years together; per-year validation and TEST metrics are printed so the year gap is visible
  * writes prob_2019_v3.tif, prob_2024_v3.tif and threshold_v3.json and prints the predicted road share for each year
Only variant B (motorway/trunk/primary), the one chosen in v2. The notebook contains no metric values.
Caveat (stated in the notebook): the labels are the 2026 OSM snapshot, applied to 2019 as well; roads built after 2019 are
slightly mislabelled as 'road' in 2019 (small, and it is the same noise v2 had for 2024 vs older roads).
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).parent
v2 = json.loads((HERE / "train_unet_v2_colab.ipynb").read_text(encoding="utf-8"))
src = ["".join(c["source"]) for c in v2["cells"]]
kinds = [c["cell_type"] for c in v2["cells"]]
assert len(src) == 10, len(src)

# ---- 0: intro --------------------------------------------------------------------------------------------------------
src[0] = r"""
# TERRAVEX: U-Net v3 (both years) - Colab

**Why v3.** In the v2 change detection, the 2024 road map had 1.57 times the predicted road of the 2019 map, and a first look at the 19 candidates without a warning flag found that most "new roads" were roads already visible in the 2019 image. The v2 model was trained on 2024 images only, so it recognises roads better in 2024.

**What v3 changes:** every training tile position is cut from the 2019 composite **and** the 2024 composite (same OSM labels), each year is normalised with its own mean/std, and a small brightness/contrast jitter is added. The model therefore cannot use "looks like 2024" as a clue. Only variant B (motorway/trunk/primary) is trained, as chosen in v2.

**Run:** Runtime > Change runtime type > **GPU**, then Runtime > **Run all**. Nothing needs uploading: the 2019 tiles are cut from `MyDrive/terravex/ml/data/raw/s2raw_2019_JanMar.tif` at the positions stored in the existing `tiles_v2` files. Results are written to `MyDrive/terravex/ml/outputs/`: `unet_v3_B_mtp_dilate1.pt`, `prob_2019_v3.tif`, `prob_2024_v3.tif`, `threshold_v3.json`.

> ### Read before trusting any number
> * Labels are the **2026 OSM snapshot rasterised with assumed widths**: weak labels, applied to 2019 as well. Roads built after 2019 are slightly mislabelled as road in 2019.
> * Everything printed is **agreement with OSM**, not map accuracy and not change-detection accuracy.
> * The test split was already used once (for v2). The v3 test is a second look; the variant and the threshold were chosen on validation only.
> * The key check is the **year gap**: compare the per-year numbers and the predicted road share of 2024 versus 2019 at the end. A smaller gap than v2 (1.57x) is the goal, not proof that changes are real.
"""

# ---- 2: settings -----------------------------------------------------------------------------------------------------
src[2] = src[2].replace("RUN_TEST = False                                                # keep False: the test split is reserved",
                        "RUN_TEST = True                                                 # v3: test once at the end (threshold fixed from validation)")
src[2] = src[2].replace("RUN_VARIANTS = ['A_all_dilate1', 'B_mtp_dilate1']", "RUN_VARIANTS = ['B_mtp_dilate1']                   # the variant chosen in v2")
assert "RUN_VARIANTS = ['B_mtp_dilate1']" in src[2] and "RUN_TEST = True" in src[2]

# ---- 3: data: both years -----------------------------------------------------------------------------------------------
src[3] = r"""
#@title 3. Data: tiles_v2 positions cut from BOTH the 2024 and the 2019 composite
import rasterio
S = 256
with rasterio.open(RAW_DIR / 's2raw_2024_JanMar.tif') as s24, rasterio.open(RAW_DIR / 's2raw_2019_JanMar.tif') as s19:
    assert s24.transform == s19.transform and s24.shape == s19.shape and s24.crs == s19.crs, 'the 2019 and 2024 composites are not on the same grid'
    A19 = s19.read([1, 2, 3, 4])                                        # uint16 (4,H,W), reflectance * 10000
    print('2019 composite', A19.shape, A19.dtype)

def pack(name):
    z = np.load(DATA_DIR / 'tiles_v2' / f'{name}.npz', allow_pickle=True)
    assert 'r0' in z.files and 'c0' in z.files, 'tiles_v2 files must contain r0/c0 (re-run scripts/15_make_tiles_v2.py)'
    r0, c0 = z['r0'], z['c0']
    X24 = z['X']
    X19 = np.stack([A19[:, r:r + S, c:c + S] for r, c in zip(r0, c0)])
    assert X19.shape == X24.shape, (X19.shape, X24.shape)
    return dict(X24=X24, X19=X19, y_all=z['y_all'], y_mtp=z['y_mtp'], tile_id=z['tile_id'])

def combine(p, years):                                                  # year index: 0 = 2024, 1 = 2019
    Xs, ya, ym, yr = [], [], [], []
    for yi, key in ((0, 'X24'), (1, 'X19')):
        if yi in years:
            Xs.append(p[key]); ya.append(p['y_all']); ym.append(p['y_mtp']); yr.append(np.full(len(p[key]), yi, np.int64))
    return dict(X=np.concatenate(Xs), y_all=np.concatenate(ya), y_mtp=np.concatenate(ym), year=np.concatenate(yr))

P_tr, P_va, P_te = pack('train_overlap'), pack('val'), pack('test')
del A19

def band_stats(X):                                                      # per-band mean/std in reflectance (0-1), from train tiles
    x = X[::3].astype(np.float64) / 10000.0
    return x.mean((0, 2, 3)).tolist(), x.std((0, 2, 3)).tolist()
NORM_BY_YEAR = {}
for yi, key, yr_name in ((0, 'X24', '2024'), (1, 'X19', '2019')):
    m_, s_ = band_stats(P_tr[key]); NORM_BY_YEAR[yr_name] = {'mean': m_, 'std': s_}
    print(yr_name, 'train band mean', [round(v, 4) for v in m_], 'std', [round(v, 4) for v in s_])
MEANS = [torch.tensor(NORM_BY_YEAR[y]['mean'], dtype=torch.float32).view(4, 1, 1) for y in ('2024', '2019')]
STDS = [torch.tensor(NORM_BY_YEAR[y]['std'], dtype=torch.float32).view(4, 1, 1) for y in ('2024', '2019')]
MEAN, STD = MEANS[0].unsqueeze(0), STDS[0].unsqueeze(0)               # (1,4,1,1) 2024 stats, used only by the sanity gates
SCALE = 10000.0

D = {'train': combine(P_tr, (0, 1)), 'val': combine(P_va, (0, 1)), 'val24': combine(P_va, (0,)), 'val19': combine(P_va, (1,)),
     'test': combine(P_te, (0, 1)), 'test24': combine(P_te, (0,)), 'test19': combine(P_te, (1,))}
for sp in ('train', 'val', 'test'):
    d = D[sp]; print(f"{sp:5s} tiles={len(d['X']):4d} (2024: {(d['year']==0).sum()}, 2019: {(d['year']==1).sum()})")
    for k in ('y_all', 'y_mtp'):
        y = d[k]; print(f"      {k}: road px={(y==1).sum():8d}  road share of labelled px={(y==1).sum()/max((y!=IGNORE).sum(),1):.4f}")

class TileDS(torch.utils.data.Dataset):
    def __init__(self, X, y, year, augment): self.X, self.y, self.year, self.augment = X, y, year, augment
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        yi = int(self.year[i])
        x = (torch.from_numpy(self.X[i].astype(np.float32)) / SCALE)
        x = (x - MEANS[yi]) / STDS[yi]                                  # (4,H,W), normalised with the tile's own year stats
        lab = torch.from_numpy(self.y[i].astype(np.int64)).unsqueeze(0)
        if self.augment:
            k = random.randint(0, 3); x, lab = torch.rot90(x, k, (1, 2)), torch.rot90(lab, k, (1, 2))
            if random.random() < .5: x, lab = x.flip(2), lab.flip(2)
            g = 1 + 0.1 * (2 * torch.rand(4, 1, 1) - 1); b = 0.15 * (2 * torch.rand(4, 1, 1) - 1)   # brightness/contrast jitter (untuned)
            x = x * g + b
        return x, lab

def make_loader(split, key, augment, steps_per_epoch=None):
    d = D[split]; ds = TileDS(d['X'], d[key], d['year'], augment)
    if augment:
        smp_ = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=steps_per_epoch * BATCH)
        return torch.utils.data.DataLoader(ds, BATCH, sampler=smp_, num_workers=2, drop_last=True)
    return torch.utils.data.DataLoader(ds, BATCH, num_workers=2)

def dilate_targets(lab, r):
    pos = (lab == 1).float()
    return F.max_pool2d(pos, 2 * r + 1, 1, r) if r > 0 else pos
"""

# ---- 7: training cell: names + checkpoint metadata ------------------------------------------------------------------------------
src[7] = src[7].replace("'norm': norm, 'train_year': 2024,", "'norm_by_year': NORM_BY_YEAR, 'train_year': 'both 2019+2024',")
src[7] = src[7].replace("unet_v2_{name}.pt", "unet_v3_{name}.pt").replace("history_v2_{name}.json", "history_v3_{name}.json")
src[7] = src[7].replace("'note': 'v2; val-selected; agreement with OSM weak labels only'", "'note': 'v3 both years; val-selected on both years; agreement with OSM weak labels only'")
assert "unet_v3_" in src[7] and "norm_by_year" in src[7] and "'norm': norm" not in src[7]

# ---- 8: run variants + per-year validation --------------------------------------------------------------------------------------
src[8] = src[8].replace("variants_val_summary.json", "variants_val_summary_v3.json")
src[8] += r"""

print('\n' + '=' * 100 + '\nPER-YEAR VALIDATION of the selected checkpoint (same threshold chosen on both years together). Year gap = how much better 2024 is than 2019.\n' + '=' * 100)
for r in results:
    ck_ = torch.load(OUT_DIR / f"unet_v3_{r['variant']}.pt", map_location=DEVICE); mdl = build_model(); mdl.load_state_dict(ck_['state_dict'])
    key_ = ck_['label_key']
    for sp in ('val24', 'val19'):
        P_, L_ = predict_split(mdl, sp, key_); mm = val_metrics(P_, L_)
        print(f"{r['variant']}  {sp}:  AP {mm['val_AP']:.4f}  bestF1 {mm['val_bestF1_strict']:.4f}  relaxedF1 {mm['val_relaxed_F1']:.4f}  predicted share {mm['predicted_share']:.4f}")
"""

# ---- 9: test (both years) + probability rasters + threshold file -------------------------------------------------------------------
src[9] = r"""
#@title 9. Test once (per year) + probability rasters for 2019 and 2024 + threshold file
CHOSEN = 'B_mtp_dilate1'
model = build_model(); ck = torch.load(OUT_DIR / f'unet_v3_{CHOSEN}.pt', map_location=DEVICE); model.load_state_dict(ck['state_dict'])
THR, KEY = float(ck['threshold']), ck['label_key']

def metrics_at(P, L, thr):
    valid = L != IGNORE; y = (L == 1); pred = (P >= thr) & valid
    tp = (pred & y).sum().float(); p = tp / pred.sum().clamp(min=1); r = tp / y.sum().clamp(min=1)
    return dict(precision=float(p), recall=float(r), f1=float(2 * p * r / (p + r).clamp(min=1e-9)),
                predicted_share=float(pred.float().sum() / valid.sum()), base_rate=float(y.float().sum() / valid.sum()))

test_by_year = {}
if RUN_TEST:
    for sp, yr in (('test24', '2024'), ('test19', '2019')):
        P_, L_ = predict_split(model, sp, KEY); test_by_year[yr] = metrics_at(P_, L_, THR)
        print(f'TEST {yr} (threshold {THR:.4f} fixed from validation). Agreement with OSM weak labels, NOT accuracy:', {k: round(v, 4) for k, v in test_by_year[yr].items()})
    print('Year gap on TEST: F1 2024 - F1 2019 =', round(test_by_year['2024']['f1'] - test_by_year['2019']['f1'], 4))

import rasterio
from rasterio.windows import Window
def hann2d(n):
    w = np.hanning(n + 2)[1:-1].astype(np.float32); return np.outer(w, w)

@torch.no_grad()
def predict_composite(year, tile=256, overlap=64, bs=8):
    model.eval()
    with rasterio.open(RAW_DIR / f's2raw_{year}_JanMar.tif') as src_:
        prof = src_.profile; H, W = src_.height, src_.width
        arr = src_.read([1, 2, 3, 4]).astype(np.float32) / SCALE
    nrm = NORM_BY_YEAR[str(year)]
    m_ = torch.tensor(nrm['mean'], dtype=torch.float32).view(4, 1, 1); s_ = torch.tensor(nrm['std'], dtype=torch.float32).view(4, 1, 1)
    acc = np.zeros((H, W), np.float32); wsum = np.zeros((H, W), np.float32); win = hann2d(tile); step = tile - overlap
    rows = list(range(0, max(H - tile, 0) + 1, step)); cols = list(range(0, max(W - tile, 0) + 1, step))
    if rows[-1] != H - tile: rows.append(H - tile)
    if cols[-1] != W - tile: cols.append(W - tile)
    batch, coords = [], []
    def flush():
        if not batch: return
        x = torch.stack(batch).to(DEVICE)
        with torch.autocast('cuda', enabled=(DEVICE == 'cuda')):
            p = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
        for (r, c), pp in zip(coords, p):
            acc[r:r + tile, c:c + tile] += pp * win; wsum[r:r + tile, c:c + tile] += win
        batch.clear(); coords.clear()
    for r in rows:
        for c in cols:
            batch.append((torch.from_numpy(arr[:, r:r + tile, c:c + tile]) - m_) / s_); coords.append((r, c))
            if len(batch) == bs: flush()
    flush()
    prob = np.clip(np.rint(acc / np.maximum(wsum, 1e-6) * 255), 0, 255).astype(np.uint8)
    prof.update(count=1, dtype='uint8', compress='deflate', nodata=None)
    with rasterio.open(OUT_DIR / f'prob_{year}_v3.tif', 'w', **prof) as dst: dst.write(prob, 1)
    return float((prob >= THR * 255).mean())

share = {}
for yr in (2019, 2024):
    t0 = time.time(); share[yr] = predict_composite(yr); print(f'prob_{yr}_v3.tif written; predicted road share {share[yr] * 100:.3f}%  [{time.time() - t0:.0f}s]')
ratio = share[2024] / max(share[2019], 1e-9)
print(f'predicted road share 2024 / 2019 = {ratio:.2f}x   (v2 model: 1.57x; closer to 1.0 means less year bias, it does not prove the changes are real)')
(OUT_DIR / 'threshold_v3.json').write_text(json.dumps({'variant': CHOSEN, 'threshold': THR, 'train_years': 'both 2019+2024',
    'predicted_road_share': {str(k): v for k, v in share.items()}, 'share_ratio_2024_over_2019': ratio, 'test_by_year_vs_osm': test_by_year,
    'note': 'agreement with OSM weak labels only; not accuracy'}, indent=1))
print('threshold_v3.json written. Download prob_2019_v3.tif, prob_2024_v3.tif and threshold_v3.json from MyDrive/terravex/ml/outputs/.')
"""

# ---- assemble ----------------------------------------------------------------------------------------------------------------
nb = {"cells": [], "metadata": v2["metadata"], "nbformat": 4, "nbformat_minor": 5}
for i, (kind, s) in enumerate(zip(kinds, src)):
    s = s.strip("\n"); lines = s.split("\n")
    cell = {"cell_type": kind, "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]], "id": f"v3c{i:02d}"}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
        ast.parse("\n".join(l for l in lines if not l.lstrip().startswith(("!", "%"))))
    nb["cells"].append(cell)
out = HERE / "train_unet_v3_bothyears_colab.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", sum(k == "code" for k in kinds), "code cells, all syntax-checked")
