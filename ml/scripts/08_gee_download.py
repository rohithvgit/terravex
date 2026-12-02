"""Matched, cloud-masked Jan-Mar median Sentinel-2 L2A composites -> tiled GeoTIFFs -> mosaic.

Both years use the identical collection, season, cloud/shadow mask, bands, grid and
reducer, so they differ only in the scene content. Output is native 10 m UTM 43N
(no resampling), uint16 = reflectance * 10000, bands B2,B3,B4,B8 + n_obs (clear
observations per pixel, a QA layer).

Tiles stay under Earth Engine's 50 MB direct-download cap; existing tiles are skipped,
so an interrupted run resumes.  Usage: python scripts/08_gee_download.py [year ...]
"""
import io
import json
import math
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.merge import merge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config

cfg, gee = load_config(), load_config("gee.yaml")
ee.Initialize(project=gee["project"])

years = [int(a) for a in sys.argv[1:]] or gee["years"]
m0, m1 = gee["season"]["start_month"], gee["season"]["end_month"]
bands, T = gee["bands"], gee["tile_px"]
res = gee["scale_m"]

# ---- grid: bbox -> UTM, snapped to the 10 m lattice --------------------------------------
w, s, e, n = cfg["aoi"]["bbox"]
tr = Transformer.from_crs("EPSG:4326", gee["crs"], always_xy=True)
xs, ys = zip(*[tr.transform(x, y) for x, y in ((w, s), (w, n), (e, s), (e, n))])
x0, ytop = math.floor(min(xs) / res) * res, math.ceil(max(ys) / res) * res
Wpx = math.ceil((max(xs) - x0) / res)
Hpx = math.ceil((ytop - min(ys)) / res)
ncol, nrow = math.ceil(Wpx / T), math.ceil(Hpx / T)
print(f"grid {Wpx}x{Hpx} px @ {res} m, {ncol}x{nrow} = {ncol * nrow} tiles per year", flush=True)


def composite(year: int):
    aoi = ee.Geometry.Rectangle([w, s, e, n])
    start = f"{year}-{m0:02d}-01"
    end = f"{year}-{m1 + 1:02d}-01" if m1 < 12 else f"{year + 1}-01-01"
    s2 = ee.ImageCollection(gee["collection"]).filterBounds(aoi).filterDate(start, end)
    prob = ee.ImageCollection(gee["cloud_prob_collection"]).filterBounds(aoi).filterDate(start, end)
    joined = ee.ImageCollection(ee.Join.saveFirst("cloud_prob").apply(
        primary=s2, secondary=prob,
        condition=ee.Filter.equals(leftField="system:index", rightField="system:index"),
    )).filter(ee.Filter.notNull(["cloud_prob"]))

    def mask(img):
        scl = img.select("SCL")
        bad = ee.Image(0)
        for c in gee["scl_mask_classes"]:
            bad = bad.Or(scl.eq(c))
        p = ee.Image(img.get("cloud_prob")).select("probability")
        return img.updateMask(p.lt(gee["cloud_prob_max"]).And(bad.Not()))

    col = joined.map(mask)
    refl = col.select(bands).median().clamp(0, gee["reflectance_scale"])
    nobs = col.select("B4").count().rename("n_obs")
    img = refl.addBands(nobs).toUint16()
    return img, {"s2_images": s2.size().getInfo(), "with_cloud_prob": joined.size().getInfo(), "start": start, "end_exclusive": end}


def fetch_tile(img, year, r, c):
    dest = DATA / "raw" / "gee" / str(year) / f"tile_r{r}_c{c}.tif"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest, "cached"
    wpx, hpx = min(T, Wpx - c * T), min(T, Hpx - r * T)
    xa, yt = x0 + c * T * res, ytop - r * T * res
    region = ee.Geometry.Rectangle([xa, yt - hpx * res, xa + wpx * res, yt], gee["crs"], False)
    params = {"region": region, "crs": gee["crs"], "crs_transform": [res, 0, xa, 0, -res, yt], "format": "GEO_TIFF"}
    last = None
    for a in range(4):
        try:
            url = img.getDownloadURL(params)
            blob = requests.get(url, timeout=900)
            blob.raise_for_status()
            data = blob.content
            if data[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(data))
                names = [x for x in z.namelist() if x.lower().endswith(".tif")]
                if len(names) == 1:
                    data = z.read(names[0])
                else:  # one tif per band: stack them
                    arrs = []
                    for nm in sorted(names):
                        with rasterio.MemoryFile(z.read(nm)) as mf, mf.open() as ds:
                            arrs.append(ds.read(1)); prof = ds.profile
                    prof.update(count=len(arrs))
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with rasterio.open(dest, "w", **prof) as d:
                        for i, arr in enumerate(arrs, 1):
                            d.write(arr, i)
                    return dest, "ok(zip-bands)"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return dest, "ok"
        except Exception as ex:  # noqa: BLE001
            last = str(ex)[:300]
            time.sleep(10 * (a + 1))
    return dest, f"FAILED: {last}"


meta_path = DATA / "interim" / "gee_composite_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
meta["grid"] = {"crs": gee["crs"], "res_m": res, "width_px": Wpx, "height_px": Hpx, "tiles": [ncol, nrow], "tile_px": T, "origin_x": x0, "origin_y_top": ytop}
meta["method"] = {k: gee[k] for k in ("collection", "cloud_prob_collection", "bands", "season", "cloud_prob_max", "scl_mask_classes", "min_valid_obs")}

for year in years:
    img, info = composite(year)
    print(year, info, flush=True)
    jobs = [(r, c) for r in range(nrow) for c in range(ncol)]
    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(lambda rc: (rc, *fetch_tile(img, year, *rc)), jobs))
    failed = [(rc, st) for rc, _, st in results if st.startswith("FAILED")]
    for rc, p, st in results:
        print(f"  {year} tile r{rc[0]} c{rc[1]}: {st}", flush=True)
    entry = {**info, "tiles_total": len(jobs), "tiles_failed": len(failed), "complete": not failed}
    if failed:
        entry["failed"] = [{"tile": list(rc), "error": st} for rc, st in failed]
        meta[str(year)] = entry
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"{year}: INCOMPLETE ({len(failed)} tiles failed); not mosaicking. Rerun to resume.", flush=True)
        continue
    srcs = [rasterio.open(p) for _, p, _ in results]
    mosaic, tf = merge(srcs)
    out = DATA / "raw" / f"s2raw_{year}_JanMar.tif"
    with rasterio.open(out, "w", driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2], count=mosaic.shape[0],
                       dtype="uint16", crs=gee["crs"], transform=tf, compress="deflate", tiled=True) as d:
        d.write(mosaic)
        d.descriptions = tuple(bands + ["n_obs"])
    for sct in srcs:
        sct.close()
    nobs = mosaic[-1]
    entry.update({
        "mosaic": str(out.name), "shape": list(mosaic.shape),
        "pixels_with_any_clear_obs": float((nobs >= 1).mean()),
        "pixels_below_min_valid_obs": float((nobs < gee["min_valid_obs"]).mean()),
        "n_obs_median": float(np.median(nobs[nobs > 0])) if (nobs > 0).any() else 0.0,
    })
    meta[str(year)] = entry
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"{year}: mosaic written, clear-obs coverage {entry['pixels_with_any_clear_obs']:.3f}", flush=True)
