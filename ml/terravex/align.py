"""Image <-> OSM alignment and epoch-to-epoch registration estimates.

Sign convention: a returned offset (dx, dy) in pixels means "the road appears at
OSM position + (dx, dy) in the image" (dx to the right/east, dy down/south).
"""
from __future__ import annotations

import cv2
import numpy as np
import shapely
from rasterio.transform import Affine


def gray_from_rgb(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def ridge_response(gray: np.ndarray, sigma: float = 1.2, norm_sigma: float = 20.0) -> np.ndarray:
    """|Laplacian of Gaussian|, divided by its local mean so contrast is comparable
    across land-cover types. Peaks along thin bright OR dark linear structures."""
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    r = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    local = cv2.GaussianBlur(r, (0, 0), norm_sigma) + 1e-3
    return r / local


def sample_way_points(geoms_3857, transform: Affine, step_px: float = 1.0):
    """Densify each way at ~step_px and return pixel coords (col,row), plus way index."""
    inv = ~transform
    res = transform.a
    cols, rows, wid = [], [], []
    for k, g in enumerate(geoms_3857):
        L = g.length
        n = max(2, int(L / (res * step_px)) + 1)
        pts = shapely.line_interpolate_point(g, np.linspace(0, L, n))
        xy = shapely.get_coordinates(pts)
        c = inv.a * xy[:, 0] + inv.b * xy[:, 1] + inv.c
        r = inv.d * xy[:, 0] + inv.e * xy[:, 1] + inv.f
        cols.append(c); rows.append(r); wid.append(np.full(len(c), k, np.int32))
    return np.concatenate(cols).astype(np.float32), np.concatenate(rows).astype(np.float32), np.concatenate(wid)


def sample_map(img: np.ndarray, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Bilinear sample img at float pixel coords (out of range -> NaN)."""
    H, W = img.shape
    cols = np.asarray(cols, np.float32)
    rows = np.asarray(rows, np.float32)
    n = len(cols)
    # cv2.remap needs every output dimension < 32767, so lay the points out on a 2-D grid, not 1 x N
    width = 2048
    pad = (-n) % width
    cg = np.pad(cols, (0, pad)).reshape(-1, width)
    rg = np.pad(rows, (0, pad)).reshape(-1, width)
    v = cv2.remap(img, cg, rg, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan).reshape(-1)[:n]
    bad = (cols < 0) | (rows < 0) | (cols > W - 1) | (rows > H - 1)
    v = v.astype(np.float32)
    v[bad] = np.nan
    return v


def block_offsets(R: np.ndarray, cols, rows, block: int, search: float, step: float, min_pts: int):
    """Best (dx,dy) per block by maximising mean ridge response at shifted centerline points."""
    H, W = R.shape
    shifts = np.arange(-search, search + 1e-6, step)
    out = []
    for r0 in range(0, H, block):
        for c0 in range(0, W, block):
            m = (cols >= c0) & (cols < c0 + block) & (rows >= r0) & (rows < r0 + block)
            # only points that stay on the raster for every tested shift (padded OSM ways extend past the edge)
            m &= (cols >= search + 1) & (cols <= W - 2 - search) & (rows >= search + 1) & (rows <= H - 2 - search)
            if m.sum() < min_pts:
                continue
            c, r = cols[m], rows[m]
            S = np.zeros((len(shifts), len(shifts)), np.float32)
            for iy, dy in enumerate(shifts):
                for ix, dx in enumerate(shifts):
                    S[iy, ix] = np.nanmean(sample_map(R, c + dx, r + dy))
            if not np.isfinite(S).any():
                continue
            iy, ix = np.unravel_index(np.nanargmax(S), S.shape)
            zero = S[len(shifts) // 2, len(shifts) // 2]
            out.append({
                "block": [int(c0 // block), int(r0 // block)], "n_points": int(m.sum()),
                "dx_px": float(shifts[ix]), "dy_px": float(shifts[iy]),
                # how peaked the surface is: (best - median) / MAD-scaled spread
                "peak_z": float((S[iy, ix] - np.median(S)) / (1.4826 * np.median(np.abs(S - np.median(S))) + 1e-9)),
                "gain_vs_zero": float(S[iy, ix] / zero) if zero > 0 else None,
            })
    return out


def phase_offsets(g1: np.ndarray, g2: np.ndarray, block: int):
    """Block-wise phase correlation between two co-gridded epochs. Returns shifts (px) of g2 relative to g1."""
    H, W = g1.shape
    win = cv2.createHanningWindow((block, block), cv2.CV_32F)
    out = []
    for r0 in range(0, H - block + 1, block):
        for c0 in range(0, W - block + 1, block):
            a, b = g1[r0:r0 + block, c0:c0 + block], g2[r0:r0 + block, c0:c0 + block]
            if a.std() < 2 or b.std() < 2:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
            out.append({"block": [c0 // block, r0 // block], "dx_px": float(dx), "dy_px": float(dy), "response": float(resp)})
    return out
