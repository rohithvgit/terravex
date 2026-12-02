"""Builds train_unet_colab.ipynb (run: python notebooks/make_notebook.py).

Generated so every code cell can be syntax-checked locally. The notebook contains no
metric values: it computes everything at run time from the tiles you upload.
"""
import ast
import json
from pathlib import Path

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md(r"""
# TERRAVEX: U-Net road segmentation (Colab)

**What this does:** trains a U-Net (`segmentation_models_pytorch`, ResNet34, 4-band input B2/B3/B4/B8, masked Dice + BCE) on **2024 Sentinel-2 tiles only**, picks a decision threshold on the **validation** blocks, and reports IoU / F1 / precision / recall on the **test** blocks. It can then write probability rasters for 2019 and 2024 for the change-detection script.

> ### Read before trusting any number this notebook prints
> * The labels are **OpenStreetMap major roads rasterised with *assumed* widths**. They are weak labels: positions are unverified (image-label alignment was inconclusive), widths are class/lane defaults, and the OSM snapshot is from 2026 while the imagery is Jan-Mar 2024.
> * So IoU/F1 below measure **agreement with OSM**, **not map accuracy** and not the accuracy of change detection or surface indicators. Those need the manually reviewed samples (30-50 locations each).
> * The val and test splits are a few geographic blocks, so the numbers are **noisy**. The bootstrap interval treats tiles as independent, but neighbouring tiles are correlated, so it is **optimistic**.
> * Road pixels are a tiny share of all pixels; roads are 5-10 m wide on 10 m pixels (mostly mixed pixels).

**Before running:** upload the project's `ml/data/processed/` folder (the `tiles/` folder and `norm.json`) to Google Drive at `MyDrive/terravex/ml/data/processed/`. For the optional inference cell also upload `ml/data/raw/s2raw_2019_JanMar.tif` and `s2raw_2024_JanMar.tif` to `MyDrive/terravex/ml/data/raw/`. Use **Runtime > Change runtime type > GPU**.
""")

code(r"""
#@title 1. Setup
!pip -q install segmentation-models-pytorch rasterio
import json, math, random, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from google.colab import drive
drive.mount('/content/drive')

DATA_DIR = Path('/content/drive/MyDrive/terravex/ml/data/processed')   # tiles/ + norm.json
RAW_DIR  = Path('/content/drive/MyDrive/terravex/ml/data/raw')         # only for the inference cell
OUT_DIR  = Path('/content/drive/MyDrive/terravex/ml/outputs'); OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260401
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '(no GPU: training will be very slow; change the runtime type)')
""")

code(r"""
#@title 2. Settings (all are assumptions / design choices, not tuned results)
ENCODER, ENCODER_WEIGHTS, IN_CH = 'resnet34', 'imagenet', 4     # ImageNet is RGB-pretrained; NIR is a new channel
IGNORE = 255                    # label value excluded from loss and metrics (ambiguous mixed pixels, tunnels, low-obs)
EPOCHS, BATCH, LR, WD = 60, 16, 3e-4, 1e-4
PATIENCE = 12                   # early stopping on validation F1 (threshold 0.5)
ROAD_TILE_OVERSAMPLE = 3.0      # tiles that contain road are sampled this many times more often in TRAINING only
TOL_PX = 1                      # tolerance for the 'relaxed' precision/recall (label position is uncertain)
N_BOOT = 500
TRAIN_YEAR = 2024               # the only year used for training
""")

code(r"""
#@title 3. Data (2024 tiles, spatial train/val/test split made by ml/scripts/12_make_tiles.py)
norm = json.loads((DATA_DIR / 'norm.json').read_text())
MEAN = np.array(norm['mean'], np.float32).reshape(1, 4, 1, 1); STD = np.array(norm['std'], np.float32).reshape(1, 4, 1, 1)
SCALE = float(norm['reflectance_scale'])

def load_split(name):
    z = np.load(DATA_DIR / 'tiles' / f'{name}.npz', allow_pickle=True)
    return z['X'], z['y'], z['tile_id']

class TileDS(torch.utils.data.Dataset):
    def __init__(self, X, y, augment):
        self.X, self.y, self.augment = X, y, augment
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = ((self.X[i:i+1].astype(np.float32) / SCALE) - MEAN) / STD           # (1,4,H,W)
        lab = self.y[i]
        valid = (lab != IGNORE).astype(np.float32)
        tgt = (lab == 1).astype(np.float32)
        x, tgt, valid = torch.from_numpy(x[0]), torch.from_numpy(tgt)[None], torch.from_numpy(valid)[None]
        if self.augment:                                                         # geometric only: radiometry must stay comparable across years
            k = random.randint(0, 3); x, tgt, valid = (torch.rot90(t, k, (1, 2)) for t in (x, tgt, valid))
            if random.random() < .5: x, tgt, valid = (t.flip(2) for t in (x, tgt, valid))
        return x, tgt, valid

Xtr, ytr, _ = load_split('train'); Xva, yva, _ = load_split('val'); Xte, yte, ids_te = load_split('test')
for n, y in (('train', ytr), ('val', yva), ('test', yte)):
    lab = (y != IGNORE).sum()
    print(f'{n:5s} tiles={len(y):4d}  road px={(y==1).sum():8d}  road share of labelled px={(y==1).sum()/max(lab,1):.4f}')
assert len(Xtr) and len(Xva) and len(Xte), 'a split is empty; rerun 12_make_tiles.py'

w = np.where((ytr == 1).reshape(len(ytr), -1).any(1), ROAD_TILE_OVERSAMPLE, 1.0)
sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(ytr), replacement=True)
dl_tr = torch.utils.data.DataLoader(TileDS(Xtr, ytr, True), BATCH, sampler=sampler, num_workers=2, drop_last=True)
dl_va = torch.utils.data.DataLoader(TileDS(Xva, yva, False), BATCH, num_workers=2)
dl_te = torch.utils.data.DataLoader(TileDS(Xte, yte, False), BATCH, num_workers=2)
""")

code(r"""
#@title 4. Model + loss (masked Dice + BCE)
import segmentation_models_pytorch as smp
model = smp.Unet(encoder_name=ENCODER, encoder_weights=ENCODER_WEIGHTS, in_channels=IN_CH, classes=1).to(DEVICE)

def masked_bce_dice(logits, target, valid, eps=1.0):
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction='none') * valid).sum() / valid.sum().clamp(min=1)
    p, t = torch.sigmoid(logits) * valid, target * valid
    inter, denom = (p * t).sum((1, 2, 3)), p.sum((1, 2, 3)) + t.sum((1, 2, 3))
    dice = 1 - (2 * inter + eps) / (denom + eps)
    return bce + dice.mean()

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler(enabled=(DEVICE == 'cuda'))
""")

code(r"""
#@title 5. Metrics (strict and relaxed), computed only on labelled (non-ignore) pixels
@torch.no_grad()
def predict(dl):
    model.eval(); P, T_, V = [], [], []
    for x, t, v in dl:
        with torch.autocast(DEVICE, enabled=(DEVICE == 'cuda')):
            p = torch.sigmoid(model(x.to(DEVICE)))
        P.append(p.float().cpu()); T_.append(t); V.append(v)
    return torch.cat(P), torch.cat(T_), torch.cat(V)

def dilate(m, r):  # binary dilation by r px (square)
    return F.max_pool2d(m, 2 * r + 1, 1, r) if r > 0 else m

def metrics_from(P, T_, V, thr, tol=TOL_PX):
    pred = (P >= thr).float() * V; lab = T_ * V
    tp, fp, fn = (pred * lab).sum(), (pred * (1 - lab) * V).sum(), ((1 - pred) * lab).sum()
    prec, rec = tp / (tp + fp).clamp(min=1), tp / (tp + fn).clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-9); iou = tp / (tp + fp + fn).clamp(min=1)
    # relaxed: a predicted pixel is correct if within tol px of a label pixel; a label pixel is found if within tol px of a prediction
    p_rel = (pred * dilate(lab, tol)).sum() / pred.sum().clamp(min=1)
    r_rel = (lab * dilate(pred, tol)).sum() / lab.sum().clamp(min=1)
    f1_rel = 2 * p_rel * r_rel / (p_rel + r_rel).clamp(min=1e-9)
    return {k: float(v) for k, v in dict(precision=prec, recall=rec, f1=f1, iou=iou, precision_relaxed=p_rel, recall_relaxed=r_rel, f1_relaxed=f1_rel).items()}
""")

code(r"""
#@title 6. Train (2024 tiles only). Best checkpoint = highest validation F1 at threshold 0.5.
best, bad, hist = -1.0, 0, []
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    model.train(); tot = 0.0; nb = 0
    for x, t, v in dl_tr:
        x, t, v = x.to(DEVICE), t.to(DEVICE), v.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, enabled=(DEVICE == 'cuda')):
            loss = masked_bce_dice(model(x).float(), t, v)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += float(loss); nb += 1
    sched.step()
    P, T_, V = predict(dl_va); m = metrics_from(P, T_, V, 0.5)
    hist.append({'epoch': ep, 'train_loss': tot / max(nb, 1), **{f'val_{k}': v for k, v in m.items()}})
    flag = ''
    if m['f1'] > best:
        best, bad = m['f1'], 0; flag = '  <- best'
        torch.save({'state_dict': model.state_dict(), 'encoder': ENCODER, 'in_channels': IN_CH, 'classes': 1, 'norm': norm,
                    'train_year': TRAIN_YEAR, 'seed': SEED, 'epoch': ep,
                    'note': 'trained on 2024 tiles vs OSM weak labels; threshold not yet chosen'}, OUT_DIR / 'unet_best.pt')
    else:
        bad += 1
    print(f'ep {ep:02d}  loss {tot/max(nb,1):.4f}  val F1@0.5 {m["f1"]:.4f}  IoU {m["iou"]:.4f}  ({time.time()-t0:.0f}s){flag}')
    if bad >= PATIENCE: print('early stop'); break
(OUT_DIR / 'train_history.json').write_text(json.dumps(hist, indent=1))
""")

code(r"""
#@title 7. Choose the threshold on VALIDATION only, then report TEST once
ck = torch.load(OUT_DIR / 'unet_best.pt', map_location=DEVICE); model.load_state_dict(ck['state_dict'])
Pv, Tv, Vv = predict(dl_va)
sweep = [(round(float(th), 2), metrics_from(Pv, Tv, Vv, th)['f1']) for th in np.arange(0.1, 0.91, 0.05)]
thr = max(sweep, key=lambda s: s[1])[0]
print('validation F1 by threshold:', sweep); print('chosen threshold (validation):', thr)

Pt, Tt, Vt = predict(dl_te)
res = metrics_from(Pt, Tt, Vt, thr)

# tile-level bootstrap (OPTIMISTIC: neighbouring tiles are spatially correlated)
rng = np.random.default_rng(SEED); n = len(Pt); boots = []
for _ in range(N_BOOT):
    idx = torch.tensor(rng.integers(0, n, n)); boots.append(metrics_from(Pt[idx], Tt[idx], Vt[idx], thr))
ci = {k: [float(np.percentile([b[k] for b in boots], 2.5)), float(np.percentile([b[k] for b in boots], 97.5))] for k in res}

report = {
    'WARNING': 'Agreement with OpenStreetMap WEAK labels (assumed widths, unverified positions, 2026 snapshot vs 2024 imagery) on a small geographic test split. NOT map accuracy; NOT change-detection or surface-indicator accuracy. Independent manual review is required before any accuracy claim.',
    'train_year': TRAIN_YEAR, 'threshold_chosen_on': 'validation', 'threshold': thr,
    'test_tiles': int(n), 'test_road_px': int((Tt * Vt).sum()), 'relaxed_tolerance_px': TOL_PX,
    'metrics_vs_osm_weak_labels': res, 'bootstrap_95ci_optimistic': ci,
    'ignored_pixels_excluded': True, 'seed': SEED,
}
(OUT_DIR / 'metrics_vs_osm_weak_labels.json').write_text(json.dumps(report, indent=2))
ck['threshold'] = thr; torch.save(ck, OUT_DIR / 'unet_best.pt')
print('\n' + '=' * 78 + '\n' + report['WARNING'] + '\n' + '=' * 78)
for k, v in res.items(): print(f'{k:20s} {v:.4f}   (95% CI, optimistic: {ci[k][0]:.3f} - {ci[k][1]:.3f})')
print(f'\ntest tiles: {n}, test road px: {report["test_road_px"]}')
""")

code(r"""
#@title 8. (Optional) Write probability rasters for 2019 and 2024 for the change-detection script
# The model was trained on 2024 only. Applying it to 2019 ASSUMES the matched composites are radiometrically
# comparable (measured median band shifts were small) and that road appearance did not change between years.
import rasterio
from rasterio.windows import Window

def hann2d(n):
    w = np.hanning(n + 2)[1:-1]; return np.outer(w, w).astype(np.float32)

@torch.no_grad()
def predict_composite(path, out_path, tile=256, overlap=64):
    model.eval()
    with rasterio.open(path) as src:
        arr = src.read([1, 2, 3, 4]).astype(np.float32) / SCALE
        prof, H, W = src.profile, src.height, src.width
    arr = (arr - MEAN[0]) / STD[0]
    acc = np.zeros((H, W), np.float32); wsum = np.zeros((H, W), np.float32)
    win = hann2d(tile); step = tile - overlap
    ys = list(range(0, max(H - tile, 0) + 1, step)); xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] != H - tile: ys.append(H - tile)
    if xs[-1] != W - tile: xs.append(W - tile)
    for y in ys:
        for x in xs:
            t = torch.from_numpy(arr[:, y:y+tile, x:x+tile])[None].to(DEVICE)
            with torch.autocast(DEVICE, enabled=(DEVICE == 'cuda')):
                p = torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
            acc[y:y+tile, x:x+tile] += p * win; wsum[y:y+tile, x:x+tile] += win
    prob = acc / np.maximum(wsum, 1e-6)
    prof.update(count=1, dtype='uint8', compress='deflate', nodata=None)
    with rasterio.open(out_path, 'w', **prof) as dst: dst.write((prob * 255).round().astype('uint8'), 1)

for yr in (2019, 2024):
    src_path = RAW_DIR / f's2raw_{yr}_JanMar.tif'
    if src_path.exists():
        predict_composite(src_path, OUT_DIR / f'prob_{yr}.tif'); print('wrote', OUT_DIR / f'prob_{yr}.tif')
    else:
        print('missing', src_path, '(upload it to run inference)')
""")

md(r"""
## After this notebook
1. Download `unet_best.pt`, `metrics_vs_osm_weak_labels.json`, `prob_2019.tif`, `prob_2024.tif` from `MyDrive/terravex/ml/outputs/` into the project's `ml/outputs/`.
2. Run `python scripts/13_change_detection.py --prob2019 outputs/prob_2019.tif --prob2024 outputs/prob_2024.tif --threshold-json outputs/metrics_vs_osm_weak_labels.json`.
3. **Review**: fill the manual review sheet and score it. Only reviewed samples can support an accuracy statement.
""")

nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
for i, (kind, src) in enumerate(cells):
    lines = src.split("\n")
    cell = {"cell_type": kind, "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]], "id": f"c{i:02d}"}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
        ast.parse("\n".join(l for l in lines if not l.lstrip().startswith(("!", "%"))))  # syntax-check (strip shell magics)
    nb["cells"].append(cell)
out = Path(__file__).with_name("train_unet_colab.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", sum(c[0] == "code" for c in cells), "code cells, all syntax-checked")
