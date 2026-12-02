"""Executes the v2 notebook's OWN functions against SYNTHETIC data to catch runtime errors and metric bugs.

This is NOT training and says nothing about real performance: random-init weights, a handful of discarded
optimizer steps, synthetic images. It checks the code paths and the metric arithmetic only.
Run (needs torch + segmentation-models-pytorch + scikit-learn):  python -m unittest tests.test_notebook_v2 -v
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    import segmentation_models_pytorch  # noqa: F401
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

ML = Path(__file__).resolve().parents[1]
NB = ML / "notebooks" / "train_unet_v2_colab.ipynb"


def cell(i):
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return "".join(nb["cells"][i]["source"])


def synthetic_split(n, seed, H=64):
    """windows with a dark-in-NIR road line; labels 0/1/255 (a ring around the road is 'ignore')."""
    rng = np.random.default_rng(seed)
    X = (rng.normal(0.12, 0.02, (n, 4, H, H)) * 10000).clip(0, 65535).astype(np.uint16)
    y = np.zeros((n, H, H), np.uint8)
    for i in range(n):
        r = int(rng.integers(10, H - 10))
        y[i, r - 1:r + 1, :] = 1
        y[i, r - 3:r - 1, :] = 255; y[i, r + 1:r + 3, :] = 255
        X[i, 3, r - 1:r + 1, :] = (X[i, 3, r - 1:r + 1, :] * 0.5).astype(np.uint16)   # road darker in NIR
    return {"X": X, "y_all": y, "y_mtp": y.copy(), "tile_id": np.array([f"s{k}" for k in range(n)])}


@unittest.skipUnless(HAVE, "torch / segmentation-models-pytorch not installed")
class NotebookV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        import torch.nn.functional as F
        from sklearn.metrics import average_precision_score
        g = {"json": json, "math": math, "np": np, "pd": pd, "torch": torch, "nn": torch.nn, "F": F, "random": __import__("random"), "time": __import__("time"),
             "average_precision_score": average_precision_score, "Path": Path, "plt": None}
        g.update(DEVICE="cpu", IGNORE=255, BATCH=4, LR=1e-3, WD=0.0, WARMUP_STEPS=2, STEPS_PER_EPOCH=3, MAX_EPOCHS=2, PATIENCE=2, POS_WEIGHT_CAP=30.0, TOL_PX=1,
                 RUN_TEST=False, ENCODER="resnet34", ENCODER_WEIGHTS=None, IN_CH=4, SEED=1)   # None: no weight download; this is a code-path test
        g["norm"] = {"mean": [0.12] * 4, "std": [0.02] * 4, "reflectance_scale": 10000}
        g["MEAN"] = torch.tensor(g["norm"]["mean"]).view(1, 4, 1, 1); g["STD"] = torch.tensor(g["norm"]["std"]).view(1, 4, 1, 1); g["SCALE"] = 10000.0
        g["D"] = {"train": synthetic_split(16, 1), "val": synthetic_split(8, 2)}
        g["OUT_DIR"] = Path(tempfile.mkdtemp())
        g["VARIANTS"] = {"A_all_dilate1": dict(label_key="y_all", dilate=1), "B_mtp_dilate1": dict(label_key="y_mtp", dilate=1)}
        exec(cell(2).split("VARIANTS =")[0].replace("BATCH, LR, WD, WARMUP_STEPS = 16, 3e-4, 1e-4, 100", "").replace("STEPS_PER_EPOCH, MAX_EPOCHS, PATIENCE = 150, 30, 8", ""), g) if False else None
        src3 = cell(3)
        # num_workers=0 only for this test: Windows cannot pickle a class created via exec() into worker processes (Colab/Linux forks, so it is fine there)
        exec(src3[src3.index("class TileDS"):].replace("num_workers=2", "num_workers=0"), g)   # TileDS, make_loader, dilate_targets
        exec(cell(5), g)                                      # model, loss, metrics
        src6 = cell(6)
        exec(src6.replace("GATE_B_PASSED = overfit_gate()", ""), g)   # define the gate, don't run it
        exec(cell(7), g)                                      # train_variant
        cls.g = g

    def test_metrics_perfect_prediction(self):
        g = self.g
        L = torch.from_numpy(g["D"]["val"]["y_all"].astype(np.uint8))
        P = (L == 1).float()
        m = g["val_metrics"](P, L)
        self.assertAlmostEqual(m["val_AP"], 1.0, places=3)
        self.assertAlmostEqual(m["val_bestF1_strict"], 1.0, places=3)
        self.assertAlmostEqual(m["val_relaxed_F1"], 1.0, places=3)

    def test_metrics_random_prediction_is_near_chance(self):
        g = self.g
        L = torch.from_numpy(g["D"]["val"]["y_all"].astype(np.uint8))
        torch.manual_seed(0)
        m = g["val_metrics"](torch.rand(L.shape), L)
        self.assertLess(m["val_bestF1_strict"], 3 * m["chance_F1_same_share"] + 0.05)
        self.assertLess(abs(m["val_AP"] - m["val_base_rate"]), 0.05)   # AP of random scores ~ base rate

    def test_one_pixel_shift_costs_strict_but_not_relaxed_f1(self):
        g = self.g
        L = torch.from_numpy(g["D"]["val"]["y_all"].astype(np.uint8))
        P = torch.roll((L == 1).float(), 1, dims=1)             # shift along the road axis: should be harmless
        P2 = torch.roll((L == 1).float(), 1, dims=2) if False else torch.roll((L == 1).float(), 1, dims=1)
        Pv = torch.roll((L == 1).float(), 1, dims=1)             # roads are horizontal lines: shift ACROSS them (rows)
        Pv = torch.roll((L == 1).float(), 1, dims=1)
        # lines are 2 px thick and horizontal (axis 2 = columns): rolling along rows (axis 1 of (N,H,W)) moves them 1 px across
        m = g["val_metrics"](Pv, L)
        self.assertLess(m["val_bestF1_strict"], 0.8)
        self.assertGreater(m["val_relaxed_F1"], 0.95)

    def test_dilate_targets_ignores_nothing_it_should_not(self):
        g = self.g
        lab = torch.zeros(1, 1, 9, 9, dtype=torch.long); lab[0, 0, 4, 4] = 1
        d = g["dilate_targets"](lab, 1)
        self.assertEqual(int(d.sum()), 9)                       # 3x3
        self.assertEqual(int(g["dilate_targets"](lab, 0).sum()), 1)

    def test_pos_weight_is_sane(self):
        pw, share = self.g["estimate_pos_weight"]("y_all", 1)
        self.assertGreater(pw, 1.0); self.assertLessEqual(pw, 30.0); self.assertTrue(0 < share < 0.5)

    def test_masked_loss_ignores_ignored_pixels(self):
        g = self.g
        logits = torch.zeros(1, 1, 8, 8); tgt = torch.zeros(1, 1, 8, 8); tgt[0, 0, :, :4] = 1
        valid_all = torch.ones(1, 1, 8, 8); valid_half = valid_all.clone(); valid_half[0, 0, :, 4:] = 0
        l_all = float(g["masked_loss"](logits, tgt, valid_all, 3.0)); l_half = float(g["masked_loss"](logits, tgt, valid_half, 3.0))
        self.assertNotAlmostEqual(l_all, l_half, places=3)      # ignoring pixels must change the loss
        bad = tgt.clone(); bad[0, 0, :, 4:] = 1                  # flipping labels ONLY on ignored pixels must change nothing
        self.assertAlmostEqual(l_half, float(g["masked_loss"](logits, bad, valid_half, 3.0)), places=5)

    def test_gate_and_variant_run_end_to_end(self):
        g = self.g
        ok = g["overfit_gate"]("y_all", n=4, steps=6, lr=1e-3)     # 6 discarded steps; pass/fail irrelevant here
        self.assertIsInstance(ok, bool)
        for name in ("A_all_dilate1", "B_mtp_dilate1"):
            res = g["train_variant"](name)
            for k in ("val_AP", "val_bestF1_strict", "val_relaxed_F1", "chance_F1_same_share", "best_epoch", "still_improving_at_end"):
                self.assertIn(k, res)
            self.assertTrue((g["OUT_DIR"] / f"unet_v2_{name}.pt").exists())


if __name__ == "__main__":
    unittest.main()
