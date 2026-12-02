"""Verify Earth Engine access and document Sentinel-2 L2A coverage of the AOI per year.

Run after `earthengine authenticate`. Prints a precise fix if the project is not usable.
"""
import json
import sys
from pathlib import Path

import ee

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, load_config

cfg, gee = load_config(), load_config("gee.yaml")
try:
    ee.Initialize(project=gee["project"])
    ee.Number(1).add(1).getInfo()  # forces a real round-trip
except Exception as e:  # noqa: BLE001
    msg = str(e)
    print("EARTH ENGINE NOT READY:", msg[:400])
    if "not registered" in msg.lower() or "not been used" in msg.lower() or "disabled" in msg.lower():
        print("-> Open https://console.cloud.google.com/earth-engine/configuration?project=" + gee["project"] +
              " and register the project for (non-commercial) Earth Engine use, then enable the Earth Engine API:"
              " https://console.cloud.google.com/apis/library/earthengine.googleapis.com?project=" + gee["project"])
    elif "credentials" in msg.lower() or "authenticate" in msg.lower():
        print("-> Run: earthengine authenticate --project " + gee["project"])
    sys.exit(1)

w, s, e_, n = cfg["aoi"]["bbox"]
aoi = ee.Geometry.Rectangle([w, s, e_, n])
m0, m1 = gee["season"]["start_month"], gee["season"]["end_month"]
out = {"project": gee["project"], "collection": gee["collection"], "season_months": [m0, m1], "years": {}}
for y in gee["coverage_check_years"]:
    col = (ee.ImageCollection(gee["collection"]).filterBounds(aoi)
           .filterDate(f"{y}-{m0:02d}-01", f"{y}-{m1 + 1:02d}-01" if m1 < 12 else f"{y + 1}-01-01"))
    tiles = col.aggregate_array("MGRS_TILE").distinct().getInfo()
    out["years"][str(y)] = {"images": col.size().getInfo(), "mgrs_tiles": tiles,
                            "cloudy_pct_median": col.aggregate_array("CLOUDY_PIXEL_PERCENTAGE").reduce(ee.Reducer.median()).getInfo()}
    print(y, out["years"][str(y)], flush=True)
(DATA / "interim").mkdir(parents=True, exist_ok=True)
(DATA / "interim" / "gee_coverage.json").write_text(json.dumps(out, indent=2))
print("saved gee_coverage.json")
