# TERRAVEX

**Road change monitoring from satellite images** (Bengaluru–Tumkur corridor, Karnataka, India)

TERRAVEX is a research prototype. It trains a U-Net to find major roads in free Sentinel-2 satellite images, compares 2019 with 2024 to flag *possible* new, missing and widened roads (plus an unvalidated road-surface reflectance indicator), and shows the results on a 3D web globe.

> **Status: unreviewed model output.** The road model is measured against OpenStreetMap labels (agreement, not true accuracy). The change candidates have **not** been verified by people, and many are false. Read the Limitations section before using any number.

## What it does

1. **Road finding (segmentation).** For every 10 m pixel, a U-Net gives the probability that it is road.
2. **Change finding.** The 2019 and 2024 road maps are compared with rules (post-classification comparison) to produce candidates: new road, missing road, widened, narrowed.
3. **Web app.** A 3D globe and map to browse, filter, inspect and download the candidates.

## Pipeline

```mermaid
flowchart LR
  A[Sentinel-2 via Earth Engine<br/>cloud-masked Jan-Mar medians<br/>2019 and 2024] --> C[256 px tiles<br/>geographic train / val / test split]
  B[OpenStreetMap major roads<br/>weak labels] --> C
  C --> D[U-Net, ResNet34 encoder<br/>trained on Colab GPU]
  D --> E[Road probability maps<br/>2019 and 2024]
  E --> F[Compare maps<br/>new / missing / widened]
  F --> G[Warning flags<br/>GeoJSON export]
  G --> H[TERRAVEX web app]
```

## Measured results

| Measurement | Result | Meaning |
| --- | --- | --- |
| Road model v3 (trained on 2019 + 2024), held-out **test** tiles, per year, at threshold 0.5 | 2024: precision 0.42, recall 0.78, F1 0.55; 2019: precision 0.39, recall 0.53, F1 0.45 | Agreement with OSM labels, not true accuracy. Test split was already used once for v2. Part of the 2019 gap is label noise (roads built after 2019 are labelled as road) |
| Road model v2 (2024 only), test | F1 0.429 (reported from the Colab run) | Superseded by v3 |
| Road model v1 (failed attempt) | F1 0.039 | Under-trained; diagnosed and fixed in v2 |
| Predicted road share (v3) | 0.87% of pixels in 2019, 0.93% in 2024 | 2024 has 1.07x more predicted road (v2 was 1.57x) |
| Stability test (v3) | Lowering the 2019 threshold to match road share: 179 new / 102 missing become 167 / 112 | Much more stable than v2 (197 / 58 became 166 / 183) |
| Change candidates (v3) | 358 in total. The site shows 341: 179 new, 102 missing, 42 widened and 18 surface-indicator segments (35 narrowed are only in the polygon file) | Unreviewed |
| Candidates with no warning flag (v3) | 29 (25 new-road) | Not the same as confirmed |
| Road surface change indicator (proxy) | 18 of 1,140 road segments (~300 m) flagged: 12 darker, 6 brighter than their surroundings in 2024 vs 2019 | Unvalidated reflectance proxy (brightness + near infrared vs a ring of nearby pixels, robust z >= 2 on both, stable surroundings). The z-scores are close to a bell curve, so most of this signal is probably noise; cannot see potholes or cracks. `ml/scripts/22_surface_change.py` |
| Accuracy of the changes | **Not measured** | No independent human review yet |
| Quick look at the 29 unflagged v3 candidates | Several still show a faint road in 2019; a few show nothing in 2019 and a clear road in 2024 | One AI reviewer, low-resolution sheet, no precision number. Figures in `ml/reports/crosscheck_v3/` with a blank verdict column. The earlier v2 look (2 likely real, 10 already there, 7 unsure of 19) is in `ml/reports/crosscheck/` |

## Limitations

- **F1 is agreement, not accuracy.** The labels are OpenStreetMap, which is incomplete and has assumed road widths.
- **Year bias, reduced but not removed.** v3 trains on both years (road share 2024/2019 fell from 1.57x to 1.07x), but held-out test tiles still find fewer OSM roads in 2019 than in 2024. New-road candidates may still be somewhat inflated.
- **Saved threshold flaw.** The v3 notebook saved a threshold of 1.0 (a saturation artefact); 0.5 was used instead (`ml/outputs/threshold_v3_used.json`). F1 is flat between 0.33 and 0.9.
- **Change list stability.** Much better in v3 (179 / 102 to 167 / 112 under the same test) but the candidates are still model output.
- **Resolution.** 10 m pixels; narrow roads are hard or impossible to see. Only motorway, trunk and primary roads were learned.
- **One region, two years.** Not tested elsewhere. Road-surface condition is only covered by an unvalidated reflectance proxy (see table); real surface condition (new tarmac, wear, potholes) needs labelled data and finer imagery.
- **Warning flags are untuned heuristics.** A flag means "check this first"; no flag does not mean confirmed.
- The website background is EOX Cloudless imagery for display only. The model used Sentinel-2 composites from Earth Engine.

## Run the website

```bash
cd web
npm install
npm run dev
```

Open the address that Vite prints (for example http://localhost:5174). Real candidates are in `web/public/changes.geojson` and `roads.geojson`. If those files are missing, clearly marked sample data in `web/public/sample/` is loaded instead.

## Reproduce the ML pipeline

Python 3.12. Install `ml/requirements.txt`. Training runs on a Colab GPU (see `ml/notebooks/`). The scripts in `ml/scripts/` are numbered in the order they run: Earth Engine download (08), OSM extraction (10), label rasters (11), tiles (15), training notebook, change detection (13), predicted roads export (19). Large data (`ml/data/`) and model weights are not in the repository.

## Cross-check of unflagged candidates

`python ml/scripts/20_crosscheck_plots.py` draws before/after true-colour images, model probabilities and the candidate outline for each unflagged candidate, and writes `ml/reports/crosscheck/crosscheck_sheet.csv` with a blank verdict column (real / already there / unsure) for a person to fill in.

## Data and credits

Contains modified Copernicus Sentinel data. Map data from OpenStreetMap contributors (ODbL). Background imagery: EOX Cloudless (CC BY-NC-SA 4.0, non-commercial) and NASA Blue Marble.

## Next steps

Review candidates with a second reviewer (this gives the first real precision figure); collect labelled data and finer imagery to validate road-surface condition; reduce the remaining year bias (for example with 2019 labels from historical OSM); compare against simple baselines; test on a second region; deploy publicly.
