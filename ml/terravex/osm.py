"""Fetch OSM highways through the public Overpass API (optionally as of a past date)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import LineString

UA = "terravex-feasibility/0.1 (research prototype)"


def build_query(bbox, classes, date: str | None) -> str:
    w, s, e, n = bbox[0], bbox[1], bbox[2], bbox[3]
    head = f'[out:json][timeout:120][maxsize:2147483648]'
    if date:
        head += f'[date:"{date}"]'
    cls = "|".join(classes)
    return f'{head};\nway["highway"~"^({cls})$"]({s},{w},{n},{e});\nout tags geom;'


def _post(endpoints, q, tries_per=2):
    last = None
    for a in range(tries_per):
        for ep in endpoints:
            try:
                r = requests.post(ep, data={"data": q}, headers={"User-Agent": UA}, timeout=150)
                if r.status_code == 200:
                    return r.json()
                last = f"{ep} HTTP {r.status_code}"
            except requests.RequestException as ex:
                last = f"{ep} {ex!r}"
        time.sleep(25 * (a + 1))
    raise RuntimeError(f"Overpass failed: {last}")


def fetch_osm(endpoints, bbox, classes, date, cache_dir: Path, grid=3, tag="all") -> dict:
    """Query a grid x grid split of bbox (public Overpass rejects big boxes), cache each
    chunk, and merge. Ways crossing chunk borders are de-duplicated by id."""
    w, s, e, n = bbox
    xs = [w + (e - w) * i / grid for i in range(grid + 1)]
    ys = [s + (n - s) * i / grid for i in range(grid + 1)]
    seen, elements, failed = set(), [], []
    for i in range(grid):
        for j in range(grid):
            cb = cache_dir / f"{tag}_chunk_{i}_{j}.json"
            if cb.exists() and cb.stat().st_size > 20:
                js = json.loads(cb.read_text(encoding="utf-8"))
            else:
                t0 = time.time()
                try:
                    js = _post(endpoints, build_query([xs[i], ys[j], xs[i + 1], ys[j + 1]], classes, date), tries_per=1)
                except RuntimeError as ex:  # keep going; later passes retry only the missing chunks
                    failed.append((i, j))
                    print(f"  [{tag}] chunk {i},{j}: FAILED ({ex}) after {time.time() - t0:.0f}s", flush=True)
                    continue
                print(f"  [{tag}] chunk {i},{j}: {len(js.get('elements', []))} ways in {time.time() - t0:.0f}s", flush=True)
                cb.parent.mkdir(parents=True, exist_ok=True)
                cb.write_text(json.dumps(js), encoding="utf-8")
            for el in js.get("elements", []):
                if el["id"] not in seen:
                    seen.add(el["id"])
                    elements.append(el)
            time.sleep(2)
    return {"elements": elements, "failed_chunks": failed, "grid": grid}


def to_gdf(osm_json: dict) -> gpd.GeoDataFrame:
    rows, geoms = [], []
    for el in osm_json.get("elements", []):
        g = el.get("geometry")
        if el.get("type") != "way" or not g or len(g) < 2:
            continue
        tags = el.get("tags", {})
        rows.append({
            "osm_id": el["id"],
            "highway": tags.get("highway"),
            "width": tags.get("width"),
            "lanes": tags.get("lanes"),
            "oneway": tags.get("oneway"),
            "surface": tags.get("surface"),
            "name": tags.get("name"),
        })
        geoms.append(LineString([(p["lon"], p["lat"]) for p in g]))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
