"""Mosaic EOX s2cloudless 2018 + 2024 over the AOI (z14), plus a small z15 probe patch."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex import DATA, REPORTS, load_config
from terravex.eox import fetch_mosaic, tile_range

cfg = load_config()
im = cfg["imagery"]
z = im["zoom"]
rng = tile_range(cfg["aoi"]["bbox"], z)
print("tile range z%d x[%d..%d] y[%d..%d] = %d tiles/year" % (z, *rng, (rng[1]-rng[0]+1)*(rng[3]-rng[2]+1)))

meta = {}
for year, layer in im["layers"].items():
    out = DATA / "raw" / f"s2_{year}_z{z}.tif"
    meta[str(year)] = fetch_mosaic(im["url"], layer, z, rng, DATA / "raw" / "eox_tiles", out, im["concurrency"])
    print(year, meta[str(year)])

# z15 probe: 8x8 z15 tiles at the centre of the AOI, 2024 only (for the resolution test)
zp = im["resolution_probe_zoom"]
cx, cy = (rng[0] + rng[1]) // 2, (rng[2] + rng[3]) // 2
prng = (cx * 2, cx * 2 + 7, cy * 2, cy * 2 + 7)
meta["probe_z15_2024"] = fetch_mosaic(im["url"], im["layers"][2024], zp, prng, DATA / "raw" / "eox_tiles", DATA / "raw" / f"probe_2024_z{zp}.tif", im["concurrency"])
meta["probe_z14_2024"] = fetch_mosaic(im["url"], im["layers"][2024], z, (cx, cx + 3, cy, cy + 3), DATA / "raw" / "eox_tiles", DATA / "raw" / "probe_2024_z14.tif", im["concurrency"])
(DATA / "interim").mkdir(parents=True, exist_ok=True)
(DATA / "interim" / "imagery_meta.json").write_text(json.dumps(meta, indent=2))
print("done")
