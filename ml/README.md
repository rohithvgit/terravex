# TERRAVEX ML

Road segmentation (U-Net) on Sentinel-2 imagery and temporal road-network change
analysis for the TERRAVEX frontend (`../web`). **No model exists yet.** This folder
currently holds the data-feasibility test only.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv C:\Users\rohit\.venvs\terravex      # outside OneDrive on purpose
C:\Users\rohit\.venvs\terravex\Scripts\python -m pip install -r requirements.txt
```

## Feasibility run (in order; each step caches, so reruns are cheap)

```powershell
python scripts/01_fetch_imagery.py        # EOX s2cloudless 2018 + 2024 -> data/raw/*.tif
python scripts/02_fetch_osm.py current    # OSM via Overpass (then: ... 2018 for history)
python scripts/03_rasterize.py            # OSM -> fractional-coverage masks
python scripts/04_alignment.py            # OSM<->image offset, 2018<->2024 registration, z15 test
python scripts/05_width_detectability.py  # smallest road width visible at 10 m
python scripts/06_review_pack.py          # blank 40-location manual review pack
python scripts/07_gee_check.py           # Earth Engine access + L2A scene counts per year
python scripts/08_gee_download.py        # matched Jan-Mar 2019 + 2024 composites -> data/raw/s2raw_*.tif
python scripts/09_gee_analysis.py        # sharpness, radiometry, registration, alignment, detectability on raw bands
python scripts/10_extract_roads_pbf.py   # major roads from data/raw/southern-zone-261130.osm.pbf
python scripts/11_rasterize_masks.py     # 10 m labels on the 2024 grid + alignment diagnostics
python scripts/12_make_tiles.py          # 256 px tiles, geographic train/val/test split
# train in Colab: notebooks/train_unet_colab.ipynb (never locally)
python scripts/13_change_detection.py --prob2019 outputs/prob_2019.tif --prob2024 outputs/prob_2024.tif   # candidates, unvalidated
python scripts/14_review_pack_v2.py      # BLANK manual review pack (test blocks only) on the raw composites -> reports/review_pack_v2/
python scripts/15_make_tiles_v2.py       # overlapping train windows + motorway/trunk/primary label set
python scripts/16_diagnose_labels.py     # data integrity, orientation, separability, F1 ceilings (no model)
python scripts/17_probe_label_shift.py   # is there a consistent label-to-image shift?
python scripts/18_baseline_floor.py      # one-feature threshold floor on VAL (diagnostic, not accuracy)
python scripts/13_change_detection.py --prob2019 outputs/prob_2019.tif --prob2024 outputs/prob_2024.tif --threshold-json outputs/threshold_v2.json   # real model output -> unreviewed candidates
python scripts/19_export_predicted_roads.py   # predicted road centerlines for the website
# train v2 in Colab: notebooks/train_unet_v2_colab.ipynb (v1 notebook superseded)
python -m unittest tests.test_change_logic tests.test_notebook_v2   # synthetic-data logic + code-path tests (the second needs CPU torch + smp, tests only)
```

Results: `reports/feasibility/FEASIBILITY.md` (human readable) and
`data/interim/*.json` (raw numbers).

## Rules this code follows
- OSM is a **weak label**, never ground truth.
- Road segmentation, change detection and surface indicators are evaluated **separately**.
- Metrics come only from manually reviewed samples. Scripts never invent them.
- Anything not from a real run is labelled sample.

## Layout
```
configs/corridor.yaml   AOI, years, width table (assumptions marked)
terravex/               eox.py osm.py rasterize.py align.py
scripts/                numbered steps above
data/                   raw/ interim/ processed/   (gitignored, large)
reports/feasibility/    figures/ review_pack/ FEASIBILITY.md
```
