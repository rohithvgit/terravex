"""Compare effective sharpness of the 2018 and 2024 EOX composites (same grid)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA
from terravex.align import gray_from_rgb

res = {}
g = {}
for y in (2018, 2024):
    with rasterio.open(DATA / "raw" / f"s2_{y}_z14.tif") as s:
        g[y] = gray_from_rgb(np.moveaxis(s.read(), 0, 2))
    lap = cv2.Laplacian(g[y], cv2.CV_32F, ksize=3)
    P = np.abs(np.fft.fftshift(np.fft.fft2(g[y][1000:3048, 1000:3048] - g[y][1000:3048, 1000:3048].mean()))) ** 2
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(2048)), np.fft.fftshift(np.fft.fftfreq(2048)), indexing="ij")
    r = np.hypot(fx, fy)
    res[str(y)] = {
        "laplacian_variance": float(lap.var()),
        "gray_std": float(g[y].std()),
        "energy_share_above_0.15cyc_px": float(P[r > 0.15].sum() / P.sum()),
        "energy_share_above_0.25cyc_px": float(P[r > 0.25].sum() / P.sum()),
    }
res["laplacian_variance_ratio_2024_over_2018"] = res["2024"]["laplacian_variance"] / res["2018"]["laplacian_variance"]
(DATA / "interim" / "sharpness.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=1))
