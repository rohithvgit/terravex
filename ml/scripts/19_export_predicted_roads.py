"""Vectorise the MODEL's predicted road masks (2019 and 2024) into centerlines for the website's road layer.

These are model predictions, unreviewed, from a model that learned only motorway/trunk/primary roads. Each line
carries which epoch(s) it was predicted in, mapped to the frontend's y0/y1 (years the road is drawn):
  both        predicted in 2019 and 2024  -> drawn 2019..2024
  2024_only   predicted in 2024 only      -> drawn in 2024 only  (the year it appeared between 2019 and 2024 is unknown)
  2019_only   predicted in 2019 only      -> drawn in 2019 only
Output: ml/outputs/roads_predicted.geojson. Memory-lean (uint8 inputs, one mask at a time).
"""
import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import ROOT, load_config
from terravex.change import dilate
from terravex.vectorize import clean_small, skeleton_lines

ap = argparse.ArgumentParser()
ap.add_argument("--prob2019", default=str(ROOT / "outputs" / "prob_2019.tif"))
ap.add_argument("--prob2024", default=str(ROOT / "outputs" / "prob_2024.tif"))
ap.add_argument("--threshold-json", default=str(ROOT / "outputs" / "threshold_v2.json"))
ap.add_argument("--out", default=str(ROOT / "outputs" / "roads_predicted.geojson"))
args = ap.parse_args()

tr = load_config("train.yaml")
tol, min_px = tr["change"]["tolerance_px"], tr["change"]["min_component_px"]
rep = json.loads(Path(args.threshold_json).read_text())
thr = float(rep["threshold"]); variant = rep.get("variant", "unknown")

def read(p):
    with rasterio.open(p) as s:
        return s.read(1), s.transform, s.crs
p19, T, crs = read(args.prob2019); p24, _, _ = read(args.prob2024)
m19, m24 = p19 >= thr * 255, p24 >= thr * 255
del p19, p24

only24 = m24 & ~dilate(m19, tol)
only19 = m19 & ~dilate(m24, tol)
both = m24 & ~only24
sets = {"both": (both, 2019, 2024), "2024_only": (only24, 2024, 2024), "2019_only": (only19, 2019, 2019)}
del m19, m24

lines, props = [], []
for name, (mask, y0, y1) in sets.items():
    mask = clean_small(mask, min_px)
    for ln in skeleton_lines(mask, min_px=4):
        xy = [T @ (c + 0.5, r + 0.5) for r, c in ln]
        lines.append(LineString(xy))
        props.append({"epoch": name, "y0": y0, "y1": y1})
    print(f"{name}: {sum(1 for p in props if p['epoch'] == name)} lines", flush=True)
    del mask

g = gpd.GeoDataFrame(props, geometry=lines, crs=crs)
g["geometry"] = g.geometry.simplify(10.0)          # 10 m: one pixel
g = g[~g.geometry.is_empty].to_crs("EPSG:4326")
g["geometry"] = shapely.set_precision(g.geometry.values, 1e-5)
g["id"] = [f"PR-{i:05d}" for i in range(len(g))]
g["class"] = "model_predicted"
fc = g.__geo_interface__
feats = [{"type": "Feature", "properties": {k: f["properties"][k] for k in ("id", "class", "y0", "y1", "epoch")}, "geometry": f["geometry"]} for f in fc["features"]]
meta = {"sample": False, "status": "model_output_unvalidated", "region": "Bengaluru–Tumkur corridor",
        "note": "Road centerlines vectorised from a U-Net's predicted masks (variant " + variant + "). Unreviewed. The model learned only motorway/trunk/primary roads (secondary and tertiary were ignored in training), "
                "so most smaller roads are absent. Years: 'both' is drawn 2019-2024, '2024_only' only in 2024, '2019_only' only in 2019; only 2019 and 2024 were observed.",
        "threshold": thr, "model_variant": variant}
Path(args.out).write_text(json.dumps({"type": "FeatureCollection", "metadata": meta, "features": feats}))
print(f"wrote {len(feats)} lines -> {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")
