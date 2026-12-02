# TERRAVEX: Development Progress

Last updated: 2026-12-01. Companion docs: `PROJECT_AUDIT.md`, `ml/reports/feasibility/FEASIBILITY.md`.

## Where we are

**Phase 0 (audit + data feasibility): done, with gaps labelled.**
Verdict: the free-data setup used here is **not sufficient** for the revised scope
(see FEASIBILITY.md §0 and §7). No model has been trained; **no accuracy metric exists**.

**Phase 0b (Earth Engine raw-band composites): done, with gaps labelled** (2026-12-01).
Matched cloud-masked Jan–Mar median composites for **2019 and 2024** (10 m, B2/B3/B4/B8 + `n_obs`)
are built and downloaded (24/24 tiles). 2018 was skipped because L2A coverage is incomplete
(18 scenes vs 37). They fix the EOX-specific problems (sharpness gap, radiometric offset) but the
overall verdict is unchanged: **labels still block training** (FEASIBILITY.md §8–§9).

**Phase 1 (labels, training tiles, Colab notebook, change-detection script): built, NOT run on a model** (2026-12-01).
Complete major-road labels from the PBF, 10 m label rasters on the 2024 grid, a leak-checked spatial
split, a Colab U-Net notebook, and the 2019-vs-2024 change script are written. **Nothing has been
trained and no metric exists.** The notebook and the change script have not been run on real model
output; the change logic is tested on synthetic fixtures only (FEASIBILITY.md §10).

**Phase 2 (diagnosis of the first Colab run + v2 notebook): built and tested on synthetic data; NOT run on real data** (2026-12-01).
v1 scored test F1 0.039 (chance at its prediction rate: ~0.024). Data checks show the pipeline and labels are fine (files match rasters, labels match vectors, no orientation bug, a pooled NIR test shows zero offset); a one-feature NIR threshold gets val F1 0.136, so v1 was most likely **under-trained and badly stopped** (inference: no v1 logs). A v2 notebook with overlapping tiles, weighting, dilation, a better stopping rule, two sanity gates and a motorway/trunk/primary variant is ready. **No val F1 for any v2 variant exists yet. No accuracy is claimed.** (FEASIBILITY.md §11)

**Phase 3 (change detection on real model output, wired into the website): done; unreviewed candidates, no accuracy claimed** (2026-12-01).
Using variant B (`threshold_v2.json`, 0.328) on `prob_2019/2024.tif`: **312 candidates** (197 new, 58 missing, 41 widening, 16 narrowing), 19 without a warning flag. The 2024 map holds 1.57x the road of the 2019 map and the new/missing split flips with a threshold change (197/58 vs 166/183), and every high-scoring candidate I looked at (9) was a road already visible in 2019. The website now shows these as **"model candidates, unreviewed"**; the invented sample data is kept in `web/public/sample/` as a clearly marked fallback. (FEASIBILITY.md §12)

## Status board

| Area | Status | Notes |
|---|---|---|
| Frontend (globe, study view, time slider, compare, panels) | Done, unchanged | Runs on **sample** data; unchanged this phase. |
| Repo audit | Done | `PROJECT_AUDIT.md`: real vs sample, data contract v1, conflicts with the new scope. |
| `ml/` skeleton, venv, dependencies | Done | Python 3.12 venv at `C:\Users\rohit\.venvs\terravex` (outside OneDrive). |
| EOX 2018 + 2024 imagery (z14) | Done | 437/437 tiles each, georeferenced GeoTIFFs. |
| OSM road download | **Incomplete** | Major classes 3/16 chunks (18.8% of AOI, SW part); minor classes 0/16; 2018 history none. Public Overpass servers at capacity. |
| OSM → masks (fractional coverage) | Done on what exists | 211 ways / 536 km; width table is an **assumption**. |
| Alignment check | **Inconclusive** | No confident peak in 20 block tests (10 per year); needs complete OSM + visual review. |
| Epoch registration 2018↔2024 | Done | Sub-pixel (p95 ≈ 3.7 m). |
| Smallest reliable road width | **Not determined** | Detection ≤ 54% even with ±5 px slack; width/class confounded; no data < 6 m. |
| Validation strategy | Proposed | FEASIBILITY.md §5. Not executed. |
| Manual review pack (v1, EOX) | Superseded | 15 windows; moved to `review_pack_eox_SUPERSEDED/`. |
| **Manual review pack v2 (raw composites)** | **Built, blank, unreviewed** | `ml/reports/review_pack_v2/`: 40 segmentation + 40 change windows, test blocks only; instructions in its README. |
| Review scoring script | Not started | Must refuse to compute metrics from unfilled rows. |
| U-Net training | **Not started (by instruction)** | Gate: FEASIBILITY.md §7. |
| Earth Engine access (`terravex-ee`) | Done | Authenticated; `earthengine-api` 1.7.53 in the venv. |
| Raw Sentinel-2 composites 2019 + 2024 (Jan–Mar, 10 m, UTM 43N) | Done | 5136×4254 px, 24/24 tiles, 99.99% clear-obs coverage, median 17/14 clear obs per pixel. `ml/data/raw/s2raw_*_JanMar.tif` |
| Sharpness / radiometry / registration on raw bands | Done | Sharpness ratio 1.00, median band shifts ≤ 0.007, p95 registration 0.8 m (lum) / 2.0 m (NIR). |
| OSM alignment on raw bands | **Still inconclusive** | 0/9 confident blocks per year. |
| Road detectability on raw bands | **Not improved** | 2024: 19% strict / 47% tolerant (EOX: 21% / 54%). No width bin ≥ 80%. OSM still partial. |
| Temporal change analysis | Not started | Imagery prerequisites now met; needs OSM history / reviewed change samples. |
| Surface indicators | Not started | Reflectance bands now exist; unvalidated, mixed-pixel dominated; "possible surface change" only. |
| FastAPI service / GeoJSON export | Not started | |
| Frontend contract v2 | Not started | See "Open decisions". A `null` guard in `StatCards.tsx` is needed before real (metric-less) output can be loaded. |
| **Phase 1** | | |
| Major roads from PBF (`southern-zone-261130.osm.pbf`) | Done | 5,677 ways / 4,166 km; motorway→tertiary only (no links, no minor roads); current snapshot, no history. |
| 10 m label rasters on the 2024 grid | Done | 357,698 road px (1.64%); 94,445 ignore px; widths assumed; coverage ≥ 0.25 = road (untuned). |
| Image-label alignment (complete roads) | **Inconclusive** | 29 blocks, 0 confident. 8 crops `A1–A8.png` await **your** review. |
| 256 px tiles + spatial split | Done, leak-checked | 169 train / 40 val / 48 test tiles; blocks 14/3/3; 63 border tiles dropped. |
| Colab U-Net notebook | **Written, not run** | `ml/notebooks/train_unet_colab.ipynb`; syntax-checked only. No metrics in it. |
| Change-detection script | **Written; logic-tested on synthetic data only** | `scripts/13_change_detection.py`; 15/15 synthetic tests; no real output exists. |
| Model trained | **v1 run: near chance** (test F1 0.039, as reported by you) | v1 notebook is superseded by v2. |
| **Phase 3** | | |
| Change detection on real output (variant B) | Done | `ml/outputs/changes_*.geojson`, `change_report.json`; 312 candidates, all `needs_review`. |
| False-positive heuristics | Done, **untuned, partly designed on the examples viewed** | Flags: both-years signal, water, cloud/shadow, field/crop, not-linear, OSM-2026 contradiction. |
| Predicted-road layer (`roads_predicted.geojson`) | Done | 494 lines; motorway/trunk/primary only. |
| Website wired to model candidates | Done; **not verified in a browser** | tsc, lint, build pass; JSON checked against UI fields. Sample data kept in `web/public/sample/`, used only as a labelled fallback. |
| Candidate precision (human review) | **Not started** | Needs a third review frame (candidates + random controls). |
| **Phase 2** | | |
| v1 failure diagnosis | Done (data side) | Data and labels intact; cause of v1 is an inference (under-training/stopping), no v1 logs seen. |
| Tiles v2 (581 overlapping train windows, 2 label sets) | Done, leak-checked | `ml/data/processed/tiles_v2/` (270 MB). |
| Colab notebook v2 + gates + variants A/B(/C) | **Written; code paths tested on synthetic data; not run on real data** | `ml/notebooks/train_unet_v2_colab.ipynb`. Test split not evaluated. |
| Val F1 per variant | **Not available** | Produced by the notebook on Colab. |
| Independent validation (reviewed windows) | **Waiting on you** | Pack v2 is ready; nothing is filled in or scored. Scoring script not written yet (must refuse unfilled rows). |

## Key findings so far (all measured on real downloads)

1. EOX z15 is interpolated; **z14 (≈9.3 m on the ground) is the real resolution**.
2. **The 2018 composite is ~35× less sharp than 2024** (Laplacian variance 444 vs 15,616) and the global brightness differs by ~−35 grey levels. The two EOX years are not comparable products; naive differencing flags ~47% of pixels.
3. 2018↔2024 **registration is fine** (sub-pixel), so it is not the main false-change risk.
4. Under assumed widths, **>98% of OSM road length is narrower than one pixel**; half of road-touched pixels are mixed.
5. EOX is tone-mapped JPEG: **no reflectance, so no credible surface indicators from it**.
6. *(Raw bands)* Matched 2019/2024 composites have **equal sharpness (ratio 1.00)**, near-equal radiometry, and **sub-pixel registration (≤ 0.2 px)**: the EOX blockers are gone.
7. *(Raw bands)* Even matched, **~7% of pixels differ by > 0.05 reflectance** between the two years: a naive difference is still not a change map.
8. *(Raw bands)* **Roads are no easier to detect on raw bands** than on EOX with the crude ridge test; OSM alignment is still unknown. The remaining blockers are labels, not imagery.
9. 2018 L2A over this AOI has half the scenes of 2019/2024 (18 vs 37), so the temporal pair is **2019 → 2024**.
10. *(Complete roads)* **5,677 major-road ways (4,166 km)**, vs 211 ways in the partial pull. Fewer than 2% carry a `width=` tag, so widths are assumed; 489 have bridge/tunnel tags (64 tunnels excluded from labels).
11. *(Labels)* **Only 5,095 pixels (about 1% of road-touched pixels) are ≥ 95% road**; at least 99.6% of road length is narrower than 1.5 px under the assumed widths. The model will learn mixed pixels.
12. *(Alignment)* Still **inconclusive on 29 blocks** (0 confident, shifts −6…+6 px). Label position is uncertain by several pixels. Eight crops await your visual review.
13. *(Split)* 169 train / 40 val / 48 test tiles; the leak guard was verified (0 adjacent train–eval or val–test tiles). **Little data**: ~11 M training pixels; 166 of 169 train tiles contain road.

## Incidents and limits (so nothing is hidden)

- **Overpass outages.** `overpass-api.de` returned 502/504 "at capacity" for nearly all requests; `z.overpass-api.de` and the mail.ru mirror worked intermittently (34 s for a tiny box). Result: 3/16 chunks. The fetcher now skips failed chunks, retries in passes, and records completeness; rerun `python scripts/02_fetch_osm.py current` to resume from cache.
- **Process mix-up.** While stopping a stuck fetch I ran a process filter that also matched my own shell wrappers and terminated them (no files or other programs were affected; your Vite dev server and Claude's extension helpers were verified still running).
- **Failed first attempts** at script edits (stale-file rejections) caused two wasted fetch launches; no data was affected.
- The review crops and statistics describe only the SW fraction of the AOI.
- **Earth Engine sign-in took several attempts**: the `!` shortcut runs in Git Bash, which strips Windows backslashes, and interactive code paste does not work through it. Sign-in finally succeeded from a normal PowerShell window; project changed to `terravex-ee` in `configs/gee.yaml`. Only Earth Engine + Cloud Platform scopes were requested (not Drive/Storage).
- **My unit bug (caught before reporting):** the first raw-band analysis fed 0–1 reflectance into routines written for 0–255 images, so the registration step skipped every block and the ridge normalisation floor was ~10% of signal. Fixed (`analysis_scale_factor = 1000`) and rerun; FEASIBILITY.md §8 contains only the corrected numbers.
- The first review pack (EOX crops) was superseded by `review_pack_v2` (raw composites, test blocks only); the old one is kept for reference only.
- **PBF file name:** the extract on disk is `southern-zone-261130.osm.pbf`, not `-latest` as in the request; I used the file that exists (snapshot 2026-11-30). It is **current roads only**.
- **Memory:** only ~1.6 GB of 15.7 GB RAM was free, so the PBF node index was kept on disk in the temp folder (outside OneDrive) and deleted afterwards.
- **Bugs I introduced and fixed during Phase 1 (found by checking, not by the user):** (1) the label script passed a `(3,H,W)` array to a `(H,W,3)` helper, so the first alignment run saw zero blocks; (2) `cv2.remap` cannot take more than 32,767 points per row, which broke alignment on the complete roads; (3) the split left 8 val tiles bordering test tiles (now dropped); (4) **my first change classifier labelled every new road that touches the network as "modified"**, which would have mislabelled almost all real new roads. It now distinguishes a strip *along* a road (widening) from a spur or lengthening (new road); regression tests added.
- **Unrun code:** the notebook (syntax-checked only) and the real-output path of `13_change_detection.py` have never run on a trained model.
- **Smoke test:** a run on the real grid used fake stand-in probabilities in a scratch folder (deleted); `ml/outputs/` is empty and `web/public/` sample files were not touched.

## Open decisions (yours)

1. **Task framing under a 10 m limit.** Segment *road corridors / major roads* and report change at corridor scale, or invest in higher-resolution imagery for narrow roads? (Recommended: the former.)
2. **Frontend contract v2.** Needed before real data can replace the sample: type renames (new / missing / modified / "possible surface change"), separate evaluation blocks with `status: sample|measured` and `n_reviewed`, polygon support, a `qa` reason (cloud / shadow / season / registration / needs-review). No redesign, only data and label changes. Approve and I'll do it next.
3. **Licence.** EOX s2cloudless is CC BY-NC-SA 4.0. Fine for research and a demo; not for commercial use.

## What you must do manually

| # | Action | Why | Effort |
|---|---|---|---|
Done already (no action needed): Earth Engine access, OSM extract download.

| # | Action | Why | Effort |
|---|---|---|---|
| 1 | **Look at `ml/reports/training_data/alignment_checks/A1.png … A8.png`** (true colour, NIR false colour, and true colour with the label outline). Note for each whether the label sits on the visible road, is offset (by how many pixels, which way), or the road isn't visible. | The only way to settle the alignment question the numbers cannot. If labels are consistently offset, tell me the offset and I'll correct it before training. | 10 min |
| 2 | **Upload to Google Drive** at `MyDrive/terravex/ml/data/processed/`: the `tiles_v2/` folder (3 `.npz` files, ~270 MB; v1's `tiles/` is no longer needed) and `norm.json`. For the inference cell also upload `ml/data/raw/s2raw_2019_JanMar.tif` and `s2raw_2024_JanMar.tif` (~155 MB each) to `MyDrive/terravex/ml/data/raw/`. | The notebook reads them from these paths (editable in cell 1). | 10–20 min upload |
| 3 | **Open `ml/notebooks/train_unet_v2_colab.ipynb` in Colab** (v1 is superseded) (upload it or open it from Drive), Runtime → Change runtime type → **GPU (T4)**, then Runtime → Run all. Allow it to mount Drive. Expect on the order of tens of minutes; it stops early on its own. | Runs two sanity gates (data overlay, overfit 8 tiles), then trains variants A and B on 2024 only and writes `unet_v2_*.pt`, `history_v2_*.json` and `variants_val_summary.json` to `MyDrive/terravex/ml/outputs/`. The test split is **not** evaluated, and the probability-raster cell (needed by the change script) is not in v2 yet; it comes after you pick a variant. **It has never been run; if a cell errors, paste me the error.** | ~1 h |
| 4 | **Download those outputs** into `ml/outputs/` and run `python scripts/13_change_detection.py --prob2019 outputs/prob_2019.tif --prob2024 outputs/prob_2024.tif --threshold-json outputs/metrics_vs_osm_weak_labels.json` (or ask me to). | Produces candidate new/missing/modified roads as GeoJSON. | minutes |
| 5 | **Review samples** (30–50 locations, a second reviewer on a subset). **Use `ml/reports/review_pack_v2/`** (read its README first; fill `review_sheet_segmentation.csv` and `review_sheet_change.csv`; judge before looking at the OSM overlay). | The only source of real accuracy numbers. The notebook's metrics are agreement with OSM, not accuracy. | 1–2 h |
| 6 | **Decide:** (a) approve the frontend contract v2 plus the `StatCards` null guard so real, metric-less output can be shown; (b) accept or change the framing (road corridors / major roads, change at corridor scale). | Unblocks showing real output in the app. | minutes |
| 7 | Optional: exclude `ml/data` from OneDrive sync ("Free up space"). | Large GeoTIFFs. | seconds |

## Next steps (proposed order)

1. You review A1–A8 (alignment) and run the notebook on Colab.
2. You fill review pack v2; I add a scoring script that refuses unfilled rows and computes road-segmentation, change-detection and surface-indicator metrics **separately**.
3. Inspect the candidate changes against imagery; tune nothing on the test blocks; report agreement-with-OSM and reviewed-sample metrics side by side, labelled as such.
4. Surface indicators ("possible surface change") only after steps 2–3, never as deterioration.
5. Frontend contract v2 + null guard; FastAPI GeoJSON endpoint. Sample files stay labelled until real, reviewed outputs exist.

## Files added this phase

```
PROJECT_AUDIT.md   DEVELOPMENT_PROGRESS.md
ml/README.md  ml/requirements.txt  ml/.gitignore  ml/configs/corridor.yaml
ml/terravex/{__init__,eox,osm,rasterize,align}.py
ml/scripts/01_fetch_imagery  02_fetch_osm  02b_build_osm_from_cache  03_rasterize
           04_alignment  04b_sharpness  05_width_detectability  05b_width_detectability_tolerant  06_review_pack (superseded)
ml/reports/feasibility/FEASIBILITY.md  review_pack_eox_SUPERSEDED/
ml/data/  (gitignored: raw tiles + GeoTIFFs, OSM chunks, masks, JSON results)

Phase 1:
ml/configs/train.yaml   ml/terravex/{pbf,change,infer,detect}.py
ml/scripts/10_extract_roads_pbf  11_rasterize_masks  12_make_tiles  13_change_detection  14_review_pack_v2
ml/reports/review_pack_v2/  (80 PNG, 2 blank CSVs, windows.geojson, pack_meta.json, README.md)
ml/notebooks/make_notebook.py  train_unet_colab.ipynb
ml/tests/test_change_logic.py   (15 synthetic-fixture tests)
ml/reports/training_data/  label_report.json  split_report.json  split_map.png  alignment_checks/A1-A8.png
ml/data/processed/  osm_major_coverage_2024grid.tif  label_road_2024grid.tif  norm.json  tiles/{train,val,test}.npz
```
```


## Phase 3 addendum (change detection on real output)
- **Year bias:** the model predicts 0.66% of pixels as road in 2024 and 0.42% in 2019 (1.57x). Lowering the 2019 threshold to equalise them changes the counts from 197 new / 58 missing to 166 / 183: the list is unstable.
- **Visual check (9 candidates, one reviewer):** the top-scoring "new roads" were roads or tracks already visible in 2019. Not a false-positive rate, but a strong warning.
- **The 0.429 test F1** you reported is agreement with OSM labels, stored in the metadata as a caveated reference; the UI shows it only as "Road model vs OSM, agreement, not accuracy".
- **Memory:** only ~0.5 GB was available, so `13_change_detection.py` was rewritten to keep probabilities as uint8, free intermediates, and read composite windows per candidate.
- **My process notes:** my first flags missed the dominant failure; I added "road-like line already visible in the other year" after looking at examples, so those examples cannot validate it. The web dev server was stopped earlier by the memory guard and I did **not** restart it; start it yourself with `npm run dev` in `web/` to look at the result.

### What to do next (yours)
1. `cd web && npm run dev`, open the study view, and click through some candidates. Check the amber banner, the ⚠ markers, the card text and the stat cards read as intended. If anything is broken, paste me the on-screen error panel.
2. Review candidates yourself (start with the unflagged ones, then a sample of flagged ones) and tell me how many look real; that is the first real precision estimate.
3. Decide whether to invest in fixing the year bias (needs 2019-era labels: OSM history) or to accept a review-queue product.
