"""Read highways from an OSM PBF extract (pyosmium) and return them as a GeoDataFrame.

The extract is a single CURRENT snapshot: it has no history, so it cannot say when a
road was mapped or built. Roads that appeared after the imagery date are present.
"""
from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import osmium
from shapely.geometry import LineString

TAGS = ("highway", "lanes", "width", "oneway", "surface", "name", "ref", "bridge", "tunnel", "layer")


def pbf_header(path: Path) -> dict:
    r = osmium.io.Reader(str(path))
    h = r.header()
    out = {"generator": h.get("generator"), "snapshot_timestamp": h.get("osmosis_replication_timestamp"), "bbox": str(h.box())}
    r.close()
    return out


def read_highways(path: Path, classes: list[str], bbox, node_cache: Path, log_every: int = 20000) -> gpd.GeoDataFrame:
    """Ways with highway=<one of classes> that have at least one node inside bbox.

    Node locations are kept in a disk-backed index (node_cache) so this works on a machine
    with little free RAM. Whole ways are kept (not clipped); callers clip to their raster.
    """
    w, s, e, n = bbox
    node_cache.parent.mkdir(parents=True, exist_ok=True)
    if node_cache.exists():
        node_cache.unlink()
    fp = (
        osmium.FileProcessor(str(path), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations(f"sparse_file_array,{node_cache.as_posix()}")  # must come before filters
        .with_filter(osmium.filter.TagFilter(*[("highway", c) for c in classes]))
    )
    rows, geoms, seen = [], [], 0
    t0 = time.time()
    for o in fp:
        if not o.is_way():
            continue
        seen += 1
        pts = [(nd.lon, nd.lat) for nd in o.nodes if nd.location.valid()]
        if len(pts) < 2:
            continue
        if not any(w <= x <= e and s <= y <= n for x, y in pts):
            continue
        rows.append({"osm_id": o.id, **{k: o.tags.get(k) for k in TAGS}})
        geoms.append(LineString(pts))
        if len(rows) % log_every == 0:
            print(f"  kept {len(rows)} ways ({seen} candidates, {time.time() - t0:.0f}s)", flush=True)
    try:
        node_cache.unlink()
    except OSError:
        pass
    print(f"  done: kept {len(rows)} of {seen} candidate ways in {time.time() - t0:.0f}s", flush=True)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
