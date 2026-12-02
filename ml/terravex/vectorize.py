"""Raster road mask -> polylines (skeleton graph tracing). Pure numpy/skimage, no extra dependencies."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize


def clean_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Drop connected components smaller than min_px."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def skeleton_lines(mask: np.ndarray, min_px: int = 3) -> list[list[tuple[int, int]]]:
    """Trace a mask's skeleton into polylines of (row, col). Junctions and endpoints split lines."""
    sk = skeletonize(mask)
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n == 0:
        return []
    pos = list(zip(ys.tolist(), xs.tolist()))
    index = {p: i for i, p in enumerate(pos)}
    nb = [[] for _ in range(n)]
    for i, (y, x) in enumerate(pos):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    j = index.get((y + dy, x + dx))
                    if j is not None:
                        nb[i].append(j)
    deg = [len(v) for v in nb]
    used: set[tuple[int, int]] = set()
    lines: list[list[int]] = []

    def walk(a: int, b: int) -> list[int]:
        used.add((min(a, b), max(a, b)))
        path, prev, cur = [a, b], a, b
        while deg[cur] == 2:
            nxt = [v for v in nb[cur] if v != prev]
            if not nxt:
                break
            nx = nxt[0]
            e = (min(cur, nx), max(cur, nx))
            if e in used:
                break
            used.add(e); path.append(nx); prev, cur = cur, nx
        return path

    for a in range(n):                      # start from endpoints / junctions
        if deg[a] != 2:
            for b in nb[a]:
                if (min(a, b), max(a, b)) not in used:
                    lines.append(walk(a, b))
    for a in range(n):                      # closed loops that have no endpoint or junction
        if deg[a] == 2:
            for b in nb[a]:
                if (min(a, b), max(a, b)) not in used:
                    lines.append(walk(a, b))
    return [[pos[i] for i in ln] for ln in lines if len(ln) >= min_px]
