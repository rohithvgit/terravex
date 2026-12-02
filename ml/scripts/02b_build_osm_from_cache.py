"""Assemble whatever OSM chunks are already cached into data/interim/osm_current.gpkg.

Used when the public Overpass servers did not deliver every chunk. Writes the exact
coverage (which chunks, which class groups) to osm_meta.json so every downstream
number can be labelled with it.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config
from terravex.osm import to_gdf

cfg = load_config()
grid = cfg["osm"]["grid"]
w, s, e, n = cfg["aoi"]["bbox"]
cdir = DATA / "raw" / "osm_current"

parts, covered = [], {}
for group in cfg["osm"]["class_groups"]:
    files = sorted(cdir.glob(f"{group}_chunk_*.json"))
    covered[group] = []
    for f in files:
        i, j = map(int, f.stem.split("_")[-2:])
        js = json.loads(f.read_text(encoding="utf-8"))
        parts.append(to_gdf(js))
        covered[group].append({"chunk": [i, j], "bbox": [w + (e - w) * i / grid, s + (n - s) * j / grid, w + (e - w) * (i + 1) / grid, s + (n - s) * (j + 1) / grid], "ways": len(js.get("elements", []))})

g = pd.concat(parts, ignore_index=True)
g = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326").drop_duplicates("osm_id")
g.to_file(DATA / "interim" / "osm_current.gpkg", driver="GPKG")
meta = {
    "current": {
        "COMPLETE": False,
        "ways": int(len(g)), "by_class": g["highway"].value_counts().to_dict(),
        "chunks_cached": {k: len(v) for k, v in covered.items()},
        "chunks_total_per_group": grid * grid,
        "area_fraction_major": round(len(covered.get("major", [])) / grid**2, 3),
        "area_fraction_minor": round(len(covered.get("minor", [])) / grid**2, 3),
        "covered": covered,
    },
    "2018": {"COMPLETE": False, "ways": 0, "note": "not fetched; Overpass history queries never succeeded"},
}
(DATA / "interim" / "osm_meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: v for k, v in meta["current"].items() if k != "covered"}, indent=1))
