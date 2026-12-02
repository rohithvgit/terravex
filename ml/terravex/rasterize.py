"""OSM ways -> metric-width road masks on the imagery grid.

OSM roads are WEAK labels: centerlines with sometimes-missing width, uneven
completeness and unknown mapping dates. Nothing here is ground truth.
"""
from __future__ import annotations

import re

import geopandas as gpd
import numpy as np
from rasterio import features
from rasterio.transform import Affine
from shapely.geometry import box

UTM = "EPSG:32643"  # UTM 43N covers the corridor; buffers are made in true metres


def _first_number(v) -> float | None:
    if v is None:
        return None
    m = re.search(r"\d+(?:\.\d+)?", str(v).replace(",", "."))
    return float(m.group()) if m else None


def assign_widths(gdf: gpd.GeoDataFrame, cfg: dict) -> gpd.GeoDataFrame:
    """Width priority: explicit `width=` tag, then `lanes=` * lane width, then class default."""
    defaults, lane_w = cfg["width_defaults_m"], cfg["lane_width_m"]
    out = gdf.copy()
    widths, src = [], []
    for _, r in out.iterrows():
        w = _first_number(r["width"])
        if w is not None and 1.5 <= w <= 40:
            widths.append(w); src.append("width_tag"); continue
        ln = _first_number(r["lanes"])
        if ln is not None and 1 <= ln <= 8:
            widths.append(ln * lane_w); src.append("lanes_tag"); continue
        widths.append(float(defaults.get(r["highway"], 4.0))); src.append("class_default")
    out["width_m"] = widths
    out["width_src"] = src
    return out


def road_polygons_3857(gdf: gpd.GeoDataFrame, out_crs: str = "EPSG:3857") -> gpd.GeoSeries:
    """Buffer each way by width/2 in metres (UTM), return polygons in `out_crs`
    (default EPSG:3857; pass the raster CRS to rasterize on another grid)."""
    g = gdf.to_crs(UTM)
    buf = [geom.buffer(w / 2.0, cap_style=1, join_style=1, quad_segs=4) for geom, w in zip(g.geometry, g["width_m"])]
    return gpd.GeoSeries(buf, crs=UTM).to_crs(out_crs)


def coverage_raster(polys: gpd.GeoSeries, transform: Affine, shape: tuple[int, int], ss: int = 4, chunk: int = 1024) -> np.ndarray:
    """Fractional road coverage per pixel (0..1) by `ss`x supersampled rasterization."""
    H, W = shape
    cov = np.zeros((H, W), np.float32)
    sidx = polys.sindex
    for r0 in range(0, H, chunk):
        for c0 in range(0, W, chunk):
            h, w = min(chunk, H - r0), min(chunk, W - c0)
            t = transform @ Affine.translation(c0, r0)
            x0, y0 = t @ (0, 0)
            x1, y1 = t @ (w, h)
            idx = sidx.query(box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
            if len(idx) == 0:
                continue
            ts = t @ Affine.scale(1.0 / ss)
            m = features.rasterize(((polys.iloc[i], 1) for i in idx), out_shape=(h * ss, w * ss), transform=ts, fill=0, dtype="uint8")
            cov[r0:r0 + h, c0:c0 + w] = m.reshape(h, ss, w, ss).mean(axis=(1, 3))
    return cov


def centerline_raster(gdf_3857: gpd.GeoDataFrame, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    return features.rasterize(((g, 1) for g in gdf_3857.geometry), out_shape=shape, transform=transform, fill=0, all_touched=True, dtype="uint8")
