"""Download EOX WMTS tiles and mosaic them into georeferenced GeoTIFFs (EPSG:3857)."""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
import requests
from rasterio.transform import from_origin

ORIGIN = 20037508.342789244
UA = "terravex-feasibility/0.1 (research prototype)"
TILE = 256


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2**z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def tile_range(bbox, z):
    x0, y1 = lonlat_to_tile(bbox[0], bbox[1], z)  # SW corner -> max y
    x1, y0 = lonlat_to_tile(bbox[2], bbox[3], z)  # NE corner -> min y
    return x0, x1, y0, y1


def pixel_size_m(z: int) -> float:
    return 2 * ORIGIN / (2**z * TILE)


def _fetch_one(session, url, dest: Path, retries=4):
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for a in range(retries):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200 and r.content:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(r.content)
                return True
            if r.status_code in (404, 410):
                return False
        except requests.RequestException:
            pass
        time.sleep(1.5 * (a + 1))
    return False


def fetch_mosaic(url_tpl: str, layer: str, z: int, rng, cache: Path, out_tif: Path, workers: int = 6):
    """Fetch tiles in `rng` (x0,x1,y0,y1), cache them, write a 3-band uint8 GeoTIFF."""
    x0, x1, y0, y1 = rng
    jobs = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    paths = {(x, y): cache / layer / str(z) / f"{x}_{y}.jpg" for x, y in jobs}

    def work(j):
        x, y = j
        return j, _fetch_one(sess, url_tpl.format(layer=layer, z=z, x=x, y=y), paths[j])

    with ThreadPoolExecutor(workers) as ex:
        results = dict(ex.map(work, jobs))
    missing = [k for k, ok in results.items() if not ok]

    W, H = (x1 - x0 + 1) * TILE, (y1 - y0 + 1) * TILE
    mosaic = np.zeros((H, W, 3), np.uint8)
    for (x, y), p in paths.items():
        if not results[(x, y)]:
            continue
        im = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert im.shape[:2] == (TILE, TILE), f"unexpected tile size {im.shape} at {x},{y}"
        mosaic[(y - y0) * TILE:(y - y0 + 1) * TILE, (x - x0) * TILE:(x - x0 + 1) * TILE] = im[:, :, ::-1]

    res = pixel_size_m(z)
    transform = from_origin(-ORIGIN + x0 * TILE * res, ORIGIN - y0 * TILE * res, res, res)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_tif, "w", driver="GTiff", height=H, width=W, count=3, dtype="uint8",
        crs="EPSG:3857", transform=transform, compress="deflate", tiled=True,
    ) as dst:
        dst.write(np.moveaxis(mosaic, 2, 0))
    return {"layer": layer, "z": z, "tiles": len(jobs), "missing": len(missing), "size": [W, H], "res_m": res}
