"""Builds train_unet_v2_colab.ipynb (run: python notebooks/make_notebook_v2.py).

v2 changes vs v1 (see ml/reports/training_data/diagnosis.json for the evidence):
  * overlapping train windows (581 vs 169) and ~4,500 optimizer steps (v1 had <= 600, possibly ~130)
  * checkpoint + early stopping on validation AVERAGE PRECISION (threshold-free), not F1 at a fixed 0.5
  * positive-class weighting, 1 px label dilation (training targets only), batch-level Dice
  * two mandatory sanity gates before any variant trains (data check, overfit 8 tiles)
  * a variant trained only on motorway/trunk/primary roads (secondary/tertiary pixels are ignored)
  * the TEST split is not evaluated here (RUN_TEST = False)
The notebook contains no metric values; everything is computed at run time.
"""
import ast
import json
from pathlib import Path

cells = []
md = lambda s: cells.append(("markdown", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

md(r"""
# TERRAVEX: U-Net v2 (diagnosis-driven) - Colab

**Why v2.** v1 scored test F1 0.039, close to what random guessing at the same prediction rate gives. Checks run outside Colab found the data is intact and aligned (stored tiles match the rasters; labels match the OSM vectors; the label-to-image offset peaks at 0 px on the NIR ridge in train, val and test). A single NIR threshold already reaches a clearly higher validation F1 than v1's network did. So v1 was most likely **under-trained and badly stopped**: 10 optimizer steps per epoch, at most 600 in total (as few as ~130 before early stopping), checkpoint chosen by F1 at a fixed threshold 0.5 on a class that is 1.5% of pixels.

**What v2 does differently:** overlapping train windows, ~4,500 steps, checkpoint on validation average precision, positive-class weighting, 1 px label dilation (training targets only), geometric augmentation (8 flips/rotations), and a motorway/trunk/primary-only variant. **Two sanity gates run first**; if the overfit-8-tiles gate fails, the pipeline is broken and no variant result should be read.

> ### Read before trusting any number this notebook prints
> * Labels are **OSM major roads rasterised with assumed widths**: weak labels. Everything below is **agreement with OSM on the VALIDATION tiles**, not map accuracy, and not change-detection or surface-indicator accuracy.
> * "Best-threshold F1" is chosen **on the same validation tiles it is reported on**, so it is **optimistic**. It is a way to compare variants, nothing more.
> * Validation is 40 tiles from 3 blocks and is spectrally different from train (brighter), so numbers are noisy and may not transfer.
> * Roads are 5-10 m wide on 10 m pixels. Strict pixel F1 is capped by alignment: a *perfect* detector that is 1 px off the label scores about 0.55, 2 px about 0.32 (measured). Look at the relaxed (1 px tolerance) column too.
> * **The test split is not evaluated here** (`RUN_TEST = False`). Keep it for one final look.

**Before running:** upload `ml/data/processed/tiles_v2/` (3 `.npz` files, ~270 MB) and `norm.json` to `MyDrive/terravex/ml/data/processed/` (so tiles are at `.../processed/tiles_v2/`). Runtime > Change runtime type > **GPU**.
""")

code(r"""
#@title 1. Setup
!pip -q install segmentation-models-pytorch rasterio scikit-learn
import json, math, random, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from google.colab import drive
drive.mount('/content/drive')

DATA_DIR = Path('/content/drive/MyDrive/terravex/ml/data/processed')
RAW_DIR  = Path('/content/drive/MyDrive/terravex/ml/data/raw')          # only for the optional inference cell
OUT_DIR  = Path('/content/drive/MyDrive/terravex/ml/outputs'); OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20260401
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else '(NO GPU: change the runtime type)')
""")

code(r"""
#@title 2. Settings (assumptions / design choices, not tuned results)
ENCODER, ENCODER_WEIGHTS, IN_CH = 'resnet34', 'imagenet', 4     # ImageNet is RGB-pretrained; NIR is a new 4th channel
IGNORE = 255
BATCH, LR, WD, WARMUP_STEPS = 16, 3e-4, 1e-4, 100
STEPS_PER_EPOCH, MAX_EPOCHS, PATIENCE = 150, 30, 8              # <= 4,500 steps (v1: <= 600). Patience counts validation-AP epochs.
POS_WEIGHT_CAP = 30.0                                           # pos_weight = min(sqrt(neg/pos), cap)  (untuned)
TOL_PX = 1                                                      # tolerance for the relaxed metrics
RUN_TEST = False                                                # keep False: the test split is reserved

VARIANTS = {   # name -> which label set, and whether to dilate the TRAINING targets by 1 px
    'A_all_dilate1': dict(label_key='y_all', dilate=1),   # motorway..tertiary, 1 px dilated targets
    'B_mtp_dilate1': dict(label_key='y_mtp', dilate=1),   # motorway/trunk/primary only; secondary+tertiary pixels IGNORED
    'C_all_nodilate': dict(label_key='y_all', dilate=0),  # ablation: isolates the effect of dilation (optional)
}
RUN_VARIANTS = ['A_all_dilate1', 'B_mtp_dilate1']
""")

code(r"""
#@title 3. Data (tiles_v2: overlapping train windows; val/test identical to v1)
norm = json.loads((DATA_DIR / 'norm.json').read_text())
MEAN = torch.tensor(norm['mean'], dtype=torch.float32).view(1, 4, 1, 1); STD = torch.tensor(norm['std'], dtype=torch.float32).view(1, 4, 1, 1)
SCALE = float(norm['reflectance_scale'])
def load(name):
    z = np.load(DATA_DIR / 'tiles_v2' / f'{name}.npz', allow_pickle=True)
    return {k: z[k] for k in ('X', 'y_all', 'y_mtp', 'tile_id')}
D = {'train': load('train_overlap'), 'val': load('val')}
if RUN_TEST: D['test'] = load('test')
for sp, d in D.items():
    print(f"{sp:5s} tiles={len(d['X']):4d} X{d['X'].shape} {d['X'].dtype}")
    for k in ('y_all', 'y_mtp'):
        y = d[k]; print(f"      {k}: road px={(y==1).sum():8d}  road share of labelled px={(y==1).sum()/max((y!=IGNORE).sum(),1):.4f}  ignore share={(y==IGNORE).mean():.4f}")

class TileDS(torch.utils.data.Dataset):
    def __init__(self, X, y, augment): self.X, self.y, self.augment = X, y, augment
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = (torch.from_numpy(self.X[i].astype(np.float32)) / SCALE).unsqueeze(0)
        x = ((x - MEAN) / STD)[0]                                       # (4,H,W)
        lab = torch.from_numpy(self.y[i].astype(np.int64)).unsqueeze(0) # (1,H,W) original labels 0/1/255
        if self.augment:                                                # the 8 dihedral transforms; radiometry untouched
            k = random.randint(0, 3); x, lab = torch.rot90(x, k, (1, 2)), torch.rot90(lab, k, (1, 2))
            if random.random() < .5: x, lab = x.flip(2), lab.flip(2)
        return x, lab

def make_loader(split, key, augment, steps_per_epoch=None):
    ds = TileDS(D[split]['X'], D[split][key], augment)
    if augment:
        smp_ = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=steps_per_epoch * BATCH)
        return torch.utils.data.DataLoader(ds, BATCH, sampler=smp_, num_workers=2, drop_last=True)
    return torch.utils.data.DataLoader(ds, BATCH, num_workers=2)

def dilate_targets(lab, r):
    pos = (lab == 1).float()
    return F.max_pool2d(pos, 2 * r + 1, 1, r) if r > 0 else pos
""")

code(r"""
#@title 4. GATE A: data sanity (stats + a look at the tiles)
x, lab = next(iter(make_loader('train', 'y_all', True, 4)))
print('batch', tuple(x.shape), 'normalised mean/std per band (train batch):', [round(float(v), 2) for v in x.mean((0, 2, 3))], [round(float(v), 2) for v in x.std((0, 2, 3))])
xv, labv = next(iter(make_loader('val', 'y_all', False)))
print('VAL batch normalised mean per band:', [round(float(v), 2) for v in xv.mean((0, 2, 3))], '(non-zero => val is spectrally different from train)')
assert torch.isfinite(x).all() and torch.isfinite(xv).all(), 'NaN/inf in inputs'
assert set(torch.unique(lab).tolist()) <= {0, 1, IGNORE}, 'unexpected label values'
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for j in range(4):
    rgb = x[j, [2, 1, 0]].permute(1, 2, 0).numpy(); rgb = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6), 0, 1)
    ax[0, j].imshow(rgb); ax[0, j].set_title('train tile (aug) true colour'); ax[0, j].axis('off')
    ov = rgb.copy(); m = (lab[j, 0] == 1).numpy(); ov[m] = [1, 0, 0]; ig = (lab[j, 0] == IGNORE).numpy(); ov[ig] = 0.5 * ov[ig] + [0, 0, 0.5]
    ax[1, j].imshow(ov); ax[1, j].set_title('label: red = road, blue = ignored'); ax[1, j].axis('off')
plt.show()
print('LOOK at the figure: red should sit on visible linear features. If it looks rotated/flipped/shifted, stop and report.')
""")

code(r"""
#@title 5. Model, loss, metrics
import segmentation_models_pytorch as smp
def build_model(): return smp.Unet(encoder_name=ENCODER, encoder_weights=ENCODER_WEIGHTS, in_channels=IN_CH, classes=1).to(DEVICE)

def masked_loss(logits, tgt, valid, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=torch.tensor(pos_weight, device=logits.device), reduction='none')
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid; t = tgt * valid
    dice = 1 - (2 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)      # BATCH-level Dice (stable when positives are rare)
    return bce + dice

def estimate_pos_weight(key, dilate):
    import cv2
    y = D['train'][key]; pos = neg = 0
    for l in y[::4]:
        v = l != IGNORE; p = (l == 1).astype(np.uint8)
        if dilate: p = cv2.dilate(p, np.ones((2 * dilate + 1,) * 2, np.uint8))
        p = (p == 1) & v; pos += int(p.sum()); neg += int((v & ~p).sum())
    return min(math.sqrt(neg / max(pos, 1)), POS_WEIGHT_CAP), pos / max(pos + neg, 1)

@torch.no_grad()
def predict_split(model, split, key):
    model.eval(); P, L = [], []
    for x, lab in make_loader(split, key, False):
        with torch.autocast('cuda', enabled=(DEVICE == 'cuda')):
            P.append(torch.sigmoid(model(x.to(DEVICE)))[:, 0].float().cpu()); L.append(lab[:, 0].to(torch.uint8))
    return torch.cat(P), torch.cat(L)

def val_metrics(P, L, tol=TOL_PX):
    # all metrics are against the ORIGINAL (undilated) labels, on labelled pixels only
    valid = L != IGNORE; y = (L == 1)
    pv, yv = P[valid], y[valid]
    ap = float(average_precision_score(yv.numpy(), pv.numpy()))
    sub = pv[torch.randperm(len(pv))[:4_000_000]]
    thrs = torch.unique(torch.quantile(sub, torch.linspace(0.5, 0.9999, 80)))
    best = (-1, None)
    for t in thrs:
        pred = pv >= t; tp = (pred & yv).sum().float(); p_ = tp / pred.sum().clamp(min=1); r_ = tp / yv.sum().clamp(min=1)
        f = float(2 * p_ * r_ / (p_ + r_).clamp(min=1e-9))
        if f > best[0]: best = (f, float(t), float(p_), float(r_), float(pred.float().mean()))
    f1, thr, prec, rec, share = best
    base = float(yv.float().mean()); chance = 2 * base * share / (base + share)
    pred_img = ((P >= thr) & valid).float().unsqueeze(1); lab_img = y.float().unsqueeze(1)
    d_lab = F.max_pool2d(lab_img, 2 * tol + 1, 1, tol); d_pred = F.max_pool2d(pred_img, 2 * tol + 1, 1, tol)
    p_rel = float((pred_img * d_lab).sum() / pred_img.sum().clamp(min=1)); r_rel = float((lab_img * d_pred).sum() / lab_img.sum().clamp(min=1))
    f1_rel = 2 * p_rel * r_rel / max(p_rel + r_rel, 1e-9)
    pred5 = pv >= 0.5; tp5 = (pred5 & yv).sum().float(); p5 = tp5 / pred5.sum().clamp(min=1); r5 = tp5 / yv.sum().clamp(min=1)
    return dict(val_AP=ap, val_bestF1_strict=f1, threshold=thr, precision=prec, recall=rec, predicted_share=share, val_relaxed_F1=f1_rel,
                chance_F1_same_share=chance, val_base_rate=base, val_F1_at_0p5=float(2 * p5 * r5 / (p5 + r5).clamp(min=1e-9)),
                prob_mean_on_positives=float(pv[yv].mean()), prob_mean_on_negatives=float(pv[~yv].mean()))
""")

code(r"""
#@title 6. GATE B: overfit 8 tiles (must pass before any variant is trained)
def overfit_gate(key='y_all', n=8, steps=600, lr=1e-3):
    X, Y = D['train']['X'], D['train'][key]
    idx = np.argsort([-(y == 1).sum() for y in Y])[:n]                   # the 8 train windows with the most road
    x = ((torch.from_numpy(X[idx].astype(np.float32)) / SCALE) - MEAN) / STD
    lab = torch.from_numpy(Y[idx].astype(np.int64)).unsqueeze(1)
    x, lab = x.to(DEVICE), lab.to(DEVICE)
    valid = (lab != IGNORE).float(); tgt = (lab == 1).float()
    pw, _ = estimate_pos_weight(key, 0)
    m = build_model(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0)
    m.train(); best_f1 = 0.0; first_loss = None
    for s in range(1, steps + 1):
        opt.zero_grad(); loss = masked_loss(m(x), tgt, valid, pw); loss.backward(); opt.step()
        first_loss = float(loss) if first_loss is None else first_loss
        if s % 50 == 0 or s == steps:
            with torch.no_grad():
                p = (torch.sigmoid(m(x)) >= 0.5).float() * valid; tp = (p * tgt).sum()
                f1 = float(2 * tp / (p.sum() + (tgt * valid).sum()).clamp(min=1)); best_f1 = max(best_f1, f1)
            print(f'  step {s:3d}  loss {float(loss):.4f}  F1 on these 8 tiles (train-mode, fixed 0.5) {f1:.3f}')
    ok = best_f1 >= 0.8
    print('GATE B', 'PASSED' if ok else 'FAILED', f'(best F1 on the memorised batch = {best_f1:.3f}; pass needs >= 0.80)')
    if not ok:
        fell = float(loss) < 0.7 * first_loss
        print('The network did not memorise 8 tiles in', steps, 'steps.',
              'The loss was still falling (' + f'{first_loss:.3f} -> {float(loss):.3f}' + '): run overfit_gate(steps=1500) before concluding anything.' if fell else
              'The loss barely moved: that points to a pipeline bug (model, loss, labels or input scaling), NOT a data-quality limit. Do not read variant results; send me this output.')
    return ok
GATE_B_PASSED = overfit_gate()
""")

code(r"""
#@title 7. Train one variant (checkpoint + early stopping on validation average precision)
def train_variant(name):
    cfg = VARIANTS[name]; key, dil = cfg['label_key'], cfg['dilate']
    pw, pos_share = estimate_pos_weight(key, dil)
    print(f'\n=== {name}: labels={key}, train-target dilation={dil}px, pos_weight={pw:.2f}, positive share of train targets={pos_share:.4f}')
    model = build_model(); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    total = STEPS_PER_EPOCH * MAX_EPOCHS
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP_STEPS) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=(DEVICE == 'cuda'))
    dl = make_loader('train', key, True, STEPS_PER_EPOCH)
    best_ap, best_ep, bad, hist, t0 = -1.0, 0, 0, [], time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); tot = 0.0
        for x, lab in dl:
            x, lab = x.to(DEVICE), lab.to(DEVICE)
            valid = (lab != IGNORE).float(); tgt = dilate_targets(lab, dil) * valid
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', enabled=(DEVICE == 'cuda')):
                loss = masked_loss(model(x).float(), tgt, valid, pw)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += float(loss)
        P, L = predict_split(model, 'val', key); m = val_metrics(P, L)
        hist.append({'epoch': ep, 'train_loss': tot / STEPS_PER_EPOCH, **m})
        flag = ''
        if m['val_AP'] > best_ap:
            best_ap, best_ep, bad, flag = m['val_AP'], ep, 0, '  <- best AP'
            torch.save({'state_dict': model.state_dict(), 'encoder': ENCODER, 'in_channels': IN_CH, 'classes': 1, 'norm': norm, 'train_year': 2024,
                        'variant': name, 'label_key': key, 'dilate': dil, 'epoch': ep, 'threshold': m['threshold'],
                        'note': 'v2; val-selected; agreement with OSM weak labels only'}, OUT_DIR / f'unet_v2_{name}.pt')
        else: bad += 1
        print(f"ep {ep:02d} loss {tot/STEPS_PER_EPOCH:.4f} | val AP {m['val_AP']:.4f}  bestF1 {m['val_bestF1_strict']:.4f}  relaxedF1 {m['val_relaxed_F1']:.4f}  (chance F1 {m['chance_F1_same_share']:.4f})  [{time.time()-t0:.0f}s]{flag}")
        if bad >= PATIENCE: print('early stop (no AP improvement)'); break
    ck = torch.load(OUT_DIR / f'unet_v2_{name}.pt', map_location=DEVICE); model.load_state_dict(ck['state_dict'])
    P, L = predict_split(model, 'val', key); final = val_metrics(P, L)
    final.update(variant=name, labels=key, dilate_px=dil, pos_weight=pw, epochs_run=ep, best_epoch=best_ep, steps_run=ep * STEPS_PER_EPOCH,
                 still_improving_at_end=(best_ep == ep))
    (OUT_DIR / f'history_v2_{name}.json').write_text(json.dumps(hist, indent=1))
    return final
""")

code(r"""
#@title 8. Run the variants and compare VALIDATION results
if not GATE_B_PASSED:
    raise SystemExit('Gate B failed: fix the pipeline before training variants (see the message above).')
results = [train_variant(n) for n in RUN_VARIANTS]
cols = ['variant', 'labels', 'dilate_px', 'epochs_run', 'best_epoch', 'still_improving_at_end', 'val_AP', 'val_bestF1_strict', 'precision', 'recall',
        'predicted_share', 'val_relaxed_F1', 'chance_F1_same_share', 'val_F1_at_0p5', 'val_base_rate']
tab = pd.DataFrame(results)[cols]
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print('\n' + '=' * 100 + '\nVALIDATION results (agreement with OSM weak labels; best-threshold F1 is chosen on the same tiles => optimistic; NOT accuracy)\n' + '=' * 100)
print(tab.round(4).to_string(index=False))
summary = {'WARNING': 'Validation-only comparison of training variants. Agreement with OSM weak labels (assumed widths, 2026 snapshot vs 2024 imagery). Best-threshold F1 is selected on the validation tiles it is reported on (optimistic). Not accuracy. The test split was not evaluated.',
           'compare_to': 'chance_F1_same_share is the F1 of random guessing at the same predicted share; a variant near it has learned almost nothing.',
           'variants': results}
(OUT_DIR / 'variants_val_summary.json').write_text(json.dumps(summary, indent=2))
for r in results:
    if r['still_improving_at_end']: print(f"NOTE {r['variant']}: best epoch was the last one -> still improving; raise MAX_EPOCHS before comparing variants.")
    if r['val_bestF1_strict'] < 2 * r['chance_F1_same_share']: print(f"WARNING {r['variant']}: best F1 is under 2x chance; treat as not learned.")
""")

code(r"""
#@title 9. (Optional, keep disabled until you have chosen ONE variant) test split + probability rasters
CHOSEN = None            # e.g. 'A_all_dilate1' after you have compared the variants on validation
if RUN_TEST and CHOSEN:
    model = build_model(); ck = torch.load(OUT_DIR / f'unet_v2_{CHOSEN}.pt', map_location=DEVICE); model.load_state_dict(ck['state_dict'])
    key = ck['label_key']; P, L = predict_split(model, 'test', key); valid = L != IGNORE; y = (L == 1)
    pred = (P >= ck['threshold']) & valid; tp = (pred & y).sum().float(); p = tp / pred.sum().clamp(min=1); r = tp / y.sum().clamp(min=1)
    print('TEST (threshold fixed from validation). Agreement with OSM weak labels, NOT accuracy:',
          dict(precision=float(p), recall=float(r), f1=float(2 * p * r / (p + r).clamp(min=1e-9))))
else:
    print('test not run (RUN_TEST=False or CHOSEN unset): the test split stays reserved.')
""")

nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
for i, (kind, src) in enumerate(cells):
    lines = src.split("\n")
    cell = {"cell_type": kind, "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]], "id": f"v2c{i:02d}"}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
        ast.parse("\n".join(l for l in lines if not l.lstrip().startswith(("!", "%"))))
    nb["cells"].append(cell)
out = Path(__file__).with_name("train_unet_v2_colab.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", sum(c[0] == "code" for c in cells), "code cells, all syntax-checked")
