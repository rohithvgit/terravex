"""Fetch OSM highways for the AOI in two class groups (major, then minor).

Snapshots: "current" (latest) and a 2018-07-01 attic snapshot (best-effort; the public
servers often cannot serve history queries, and that is reported, not hidden).
Chunks are cached, so re-running resumes where it stopped.
Usage: python scripts/02_fetch_osm.py [current] [2018]
"""
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config
from terravex.osm import fetch_osm, to_gdf

cfg = load_config()
o = cfg["osm"]
only = sys.argv[1:]  # optional restriction to named snapshots
meta_path = DATA / "interim" / "osm_meta.json"
MAX_PASSES = 6
meta = {}  # rebuilt each run (an earlier failed run must not leave stale entries)

for name, date in o["snapshots"].items():
    name = str(name)
    if only and name not in only:
        continue
    parts, ok = [], {}
    for group, classes in o["class_groups"].items():
        js = None
        for attempt in range(1, MAX_PASSES + 1):  # each pass retries only the chunks still missing
            js = fetch_osm(o["endpoints"], cfg["aoi"]["bbox"], classes, date, DATA / "raw" / f"osm_{name}", o["grid"], tag=group)
            if not js["failed_chunks"]:
                break
            print(f"[{name}/{group}] pass {attempt}: {len(js['failed_chunks'])} chunk(s) missing, waiting before retry", flush=True)
            time.sleep(45)
        missing = len(js["failed_chunks"])
        ok[group] = {"complete": missing == 0, "missing_chunks": missing, "of": o["grid"] ** 2}
        if js["elements"]:
            parts.append(to_gdf(js))  # partial data is kept but flagged incomplete in osm_meta.json
        print(f"[{name}/{group}] {'complete' if missing == 0 else f'INCOMPLETE, {missing} chunk(s) missing'}", flush=True)
    if parts:
        g = pd.concat(parts, ignore_index=True)
        g = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326").drop_duplicates("osm_id")
        (DATA / "interim").mkdir(parents=True, exist_ok=True)
        g.to_file(DATA / "interim" / f"osm_{name}.gpkg", driver="GPKG")
        meta[name] = {"groups_ok": ok, "ways": int(len(g)), "by_class": g["highway"].value_counts().to_dict()}
    else:
        meta[name] = {"groups_ok": ok, "ways": 0}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(name, {k: v for k, v in meta[name].items() if k != "by_class"}, flush=True)
