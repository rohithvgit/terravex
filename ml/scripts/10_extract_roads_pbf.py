"""Extract major roads for the corridor from the Geofabrik southern-zone PBF.

Classes: motorway, trunk, primary, secondary, tertiary (NOT *_link ramps, NOT minor roads).
Writes data/interim/osm_major_pbf.gpkg (+ widths, see assign_widths) and osm_pbf_meta.json.
Replaces the partial Overpass pull (3/16 chunks) for the major classes.

Usage: python scripts/10_extract_roads_pbf.py [path/to/file.osm.pbf]
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geopandas as gpd
from pyproj import Transformer
from terravex import DATA, load_config
from terravex.pbf import pbf_header, read_highways
from terravex.rasterize import assign_widths

cfg = load_config()
pbf = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "raw" / "southern-zone-261130.osm.pbf"
CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary"]
w, s, e, n = cfg["aoi"]["bbox"]
pad = 0.03  # ~3 km so ways crossing the AOI edge are complete
hdr = pbf_header(pbf)
print("PBF:", pbf.name, hdr, flush=True)

g = read_highways(pbf, CLASSES, (w - pad, s - pad, e + pad, n + pad), Path(tempfile.gettempdir()) / "terravex_nodes.cache")
g = g.drop_duplicates("osm_id").reset_index(drop=True)
g = assign_widths(g, cfg)
g["length_m"] = g.to_crs("EPSG:32643").length.values
(DATA / "interim").mkdir(parents=True, exist_ok=True)
g.to_file(DATA / "interim" / "osm_major_pbf.gpkg", driver="GPKG")

by = {}
for cls, sub in g.groupby("highway"):
    by[cls] = {"ways": int(len(sub)), "length_km": round(float(sub["length_m"].sum() / 1000), 1),
               "width_src": {k: round(float((sub["width_src"] == k).mean()), 3) for k in ("width_tag", "lanes_tag", "class_default")}}
meta = {
    "source": pbf.name, "header": hdr, "classes": CLASSES, "links_excluded": True, "minor_roads_excluded": True,
    "aoi_bbox": [w, s, e, n], "padding_deg": pad, "ways": int(len(g)), "length_km": round(float(g["length_m"].sum() / 1000), 1),
    "by_class": by, "oneway_ways": int(g["oneway"].isin(["yes", "-1", "true", "1"]).sum()),
    "bridge_or_tunnel_ways": int((g["bridge"].notna() | g["tunnel"].notna()).sum()),
    "limits": [
        "single current snapshot (no history): roads built or mapped after the imagery date are included",
        "widths are tag/lane/class-default assumptions, not measurements",
        "OSM-to-image alignment unknown (see FEASIBILITY.md); labels are weak",
    ],
}
(DATA / "interim" / "osm_pbf_meta.json").write_text(json.dumps(meta, indent=2))
print(json.dumps({k: v for k, v in meta.items() if k not in ("header", "limits")}, indent=1))
