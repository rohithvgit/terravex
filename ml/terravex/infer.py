"""Sliding-window inference with trained U-Net weights (needs torch + segmentation-models-pytorch).

Not used until you have a checkpoint from the Colab notebook. The Colab notebook can also write the
probability rasters itself (its last cell), in which case this module is not needed locally.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio


def predict_prob(composite: Path, weights: Path, out_tif: Path | None = None, tile: int = 256, overlap: int = 64, device: str | None = None) -> np.ndarray:
    import segmentation_models_pytorch as smp  # imported lazily: heavy, and optional locally
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(weights, map_location="cpu")
    model = smp.Unet(ck["encoder"], encoder_weights=None, in_channels=ck["in_channels"], classes=ck["classes"])
    model.load_state_dict(ck["state_dict"])
    model.to(dev).eval()
    norm = ck["norm"]
    mean = np.array(norm["mean"], np.float32).reshape(4, 1, 1)
    std = np.array(norm["std"], np.float32).reshape(4, 1, 1)
    scale = float(norm["reflectance_scale"])

    with rasterio.open(composite) as src:
        arr = (src.read([1, 2, 3, 4]).astype(np.float32) / scale - mean) / std
        prof, H, W = src.profile, src.height, src.width
    win = np.outer(np.hanning(tile + 2)[1:-1], np.hanning(tile + 2)[1:-1]).astype(np.float32)
    step = tile - overlap
    ys = list(range(0, max(H - tile, 0) + 1, step))
    xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] != H - tile:
        ys.append(H - tile)
    if xs[-1] != W - tile:
        xs.append(W - tile)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    with torch.no_grad():
        for y in ys:
            for x in xs:
                t = torch.from_numpy(arr[:, y:y + tile, x:x + tile])[None].to(dev)
                p = torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
                acc[y:y + tile, x:x + tile] += p * win
                wsum[y:y + tile, x:x + tile] += win
    prob = acc / np.maximum(wsum, 1e-6)
    if out_tif is not None:
        prof.update(count=1, dtype="uint8", compress="deflate", nodata=None)
        with rasterio.open(out_tif, "w", **prof) as dst:
            dst.write((prob * 255).round().astype("uint8"), 1)
    return prob
