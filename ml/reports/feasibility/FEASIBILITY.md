# TERRAVEX: Data Feasibility Test (Bengaluru–Tumkur corridor)

Run date: 2026-12-01. Code: `ml/scripts/01…06`. Raw numbers: `ml/data/interim/*.json`
(gitignored, regenerate with the scripts).

> ## Verdict: **the dataset is NOT sufficient yet** for the revised scope.
> Not because the idea is infeasible, but because this run used the cheapest free inputs
> (EOX display composites + a partial OSM pull), and the test shows concrete problems
> with them. What *is* established: tile access works, the 2018 and 2024 composites
> register to sub-pixel accuracy, and EOX z15 adds no real detail. What is **not**
> established: OSM-to-image alignment, the smallest reliable road width, and anything
> about change or surface detection. **No model metric exists or is claimed.**

> **Update (same day): §8–§9 add matched raw Sentinel-2 composites (2019 vs 2024) from Earth Engine.**
> They remove the EOX-specific blockers (sharpness gap, radiometric offset) but do **not** change the
> overall verdict: labels (partial OSM, unknown alignment, no history, no reviewed samples) still block
> training. §1–§7 describe the EOX-only run and are kept for reference.

## 0. What is incomplete (read this first)

| Item | Planned | Actually obtained | Consequence |
|---|---|---|---|
| OSM roads, major classes | 16/16 chunks | **3/16 chunks (18.8% of the AOI)** | Analysis covers only the SW part of the AOI. **The NH-48 corridor itself is mostly NOT covered** (Nelamangala, and the path north-east of it, fall in missing chunks). |
| OSM roads, minor classes (residential, service, track, unclassified) | 16/16 | **0/16** | **Roads narrower than ~6 m cannot be assessed at all.** |
| OSM history (2018-07-01 snapshot) | yes | **none** (public Overpass history queries never succeeded) | No OSM-derived temporal labels; change detection has no weak-label source yet. |
| Manual review pack | 40 locations | **15 locations**, 0 reviewed | Strata `<6 m` has 1 location and `>=14 m` has 0 because no such ways were downloaded. |
| OSM→image alignment | measured offset | **inconclusive** (§3) | Everything that samples imagery at OSM positions carries unknown misregistration. |
| Raw Sentinel-2 bands | not attempted | not obtained | EOX serves tone-mapped JPEG composites (see §2.3). |

Cause of the OSM gap: the free public Overpass servers returned `502/504 at capacity`
for most requests (details in `DEVELOPMENT_PROGRESS.md`). The fetch code resumes from
cache, so rerunning `02_fetch_osm.py` completes it when a server is responsive.

## 1. Imagery obtained (real)

| | 2018 | 2024 |
|---|---|---|
| Source | EOX `s2cloudless-2018` | EOX `s2cloudless-2024` |
| Tiles | 437 / 437 (0 missing) | 437 / 437 (0 missing) |
| Grid | 5888 × 4864 px, EPSG:3857, z14 | same |
| Pixel | 9.55 m (Web Mercator) = **9.30 m on the ground** at 13.2°N | same |
| Extent | about 55 km × 45 km | same |

Both are annual cloud-free composites in 8-bit JPEG RGB. Licence CC BY-NC-SA 4.0
(non-commercial); attribution is displayed in the web app.

## 2. Findings about the imagery itself

### 2.1 z14 is the native resolution; z15 is interpolated
Probe on a 4×4-tile (z14) / 8×8-tile (z15) patch of 2024, same ground area:

| Measure | Value |
|---|---|
| Correlation, z15 downsampled vs z14 | 0.995 (RMSE 4.5 grey levels) |
| High-frequency energy share (>0.25 cycles/px), z15 | 0.00188 |
| …same, bicubic-upsampled z14 (control) | 0.00189 |

z15 matches the interpolated control to three digits, so it carries **no detail beyond
z14**. Use z14 (≈10 m) and ignore deeper zoom levels for modelling.

### 2.2 The 2018 and 2024 composites are NOT equivalent products
| Measure | 2018 | 2024 |
|---|---|---|
| Laplacian variance | 444 | 15,616 (**35×** higher) |
| Energy share above 0.25 cycles/px | 0.28% | 5.75% (**~20×**) |
| Grey-level std | 22.4 | 39.4 |

The 2018 composite is far blurrier and lower-contrast (visible in the review crops: the
2018 panel looks smoothed next to 2024). Its high-frequency share is close to that of
interpolated data. **A model trained on 2024 will not transfer to 2018, and a
2018→2024 difference would mostly measure the sharpness gap.** Mitigations are in §6.

### 2.3 Radiometry is not comparable and is not reflectance
- Global median shift 2024 − 2018 per channel (R,G,B): **−31, −35, −39** grey levels (2024 is much darker).
- After removing that global offset, **47.5%** of pixels still differ by more than 20 grey levels (mean over RGB) and **17.4%** by more than 40; on OSM road pixels, 44.8% differ by more than 20.
- These fractions mix real change, composite/season/processing differences, registration and JPEG noise, so they are an **upper bound on naive-differencing false alarms, not an error rate**. The practical reading: **plain differencing of these two images is unusable.**
- The EOX files are tone-mapped 8-bit JPEG RGB. Reflectance, NIR and calibrated brightness are not recoverable from them, so **surface indicators (reflectance/brightness/texture) cannot be computed credibly from EOX**.

### 2.4 Epoch registration is good
Block-wise phase correlation, 2018 vs 2024 (20 blocks of 1024 px, all with response > 0.05, median response 0.56):

| | dx (px) | dy (px) |
|---|---|---|
| median | −0.31 | −0.17 |
| 5th–95th pct | −0.36 … −0.27 | −0.20 … −0.13 |

95th-percentile absolute shift **≈ 3.7 m (< 0.4 px)**. Between-year registration error
is below one pixel on this evidence, so it is a minor, not dominant, source of false
change. Caveat: measured on whole-image texture, not on roads specifically.

## 3. OSM weak labels

### 3.1 What was downloaded
211 ways, 536 km, **major classes only, 3/16 chunks** (see §0):
tertiary 162 ways (368 km), trunk 16 (68 km), primary 16 (48 km), secondary 14 (51 km),
trunk_link 2, tertiary_link 1. 38 ways are `oneway`.

### 3.2 Widths are assumed, not measured
No downloaded way has a numeric `width=` tag (0%). Widths used for rasterization:
`lanes=` × 3.25 m where tagged (all 16 trunk ways, 62% of primary, 21% of secondary,
11% of tertiary), otherwise the class default in `configs/corridor.yaml`
(**assumptions**: tertiary 6.5 m, secondary 8 m, primary 10 m). Dual carriageways mapped
as two oneway ways each get a single-carriageway width.

Share of road **length** thinner than one image pixel (9.30 m): tertiary **98%**, secondary 100%,
trunk 100% (per carriageway), primary 56%. **100% of all downloaded length is thinner than 1.5 px (14 m).**
After 4× supersampled rasterization, **49.6%** of pixels touched by any road have less than
50% road coverage (mixed pixels); only 584 pixels are ≥ 95% road.

**Implication:** under these assumed widths essentially every OSM road is *sub-pixel to ~1 pixel wide*.
A U-Net would be learning a thin, mixed-pixel, weakly-aligned target.

### 3.3 Alignment of OSM to the imagery: **inconclusive**
Method: per 1024-px block, search ±6 px for the shift that maximises the mean normalised
|LoG| ridge response along the OSM centerlines (major roads only), 10 blocks per year.

| | 2024 vs OSM | 2018 vs OSM |
|---|---|---|
| Blocks with a confident peak (peak z ≥ 5) | **0 / 10** | **0 / 10** |
| Peak z range | 1.8 – 2.8 | 1.5 – 3.6 |
| Best (dx, dy) range, px | −3 … +6, −4.5 … +3 | −4.5 … +6, −5 … +6 |
| Gain over zero offset | 1.04× – 1.36× (median ≈ 1.12×) | 1.08× – 1.33× |

The best shifts scatter in sign and size and no block has a distinct peak, so **no
systematic offset can be claimed, and OSM could be well aligned or off by several pixels
(30–50 m)**: this test cannot tell. Treat alignment as **unknown** until reviewed visually
(review pack) or tested with a stronger method on complete data. Manual spot-check of two
crops (L02, L12) showed the thin red OSM mask tracing at most a faint linear feature in the
2024 crop, which is consistent with "roads this narrow are barely visible", not with a
verified alignment.

## 4. Smallest road width reliably represented: **not determined**

Test (script 05): per OSM way, mean ridge response along the centerline versus 12 randomly displaced copies of the same way; "detected" if it beats all copies. The test is calibrated: measured false-positive rate **8.1%** vs nominal 7.7%.

| Variant | Ways | Detected overall | 6–8 m | 8–10 m | 10–14 m |
|---|---|---|---|---|---|
| Strict (zero offset) | 198 | **21.2%** | 20.7% | 23.5% | 33.3% |
| Alignment-tolerant (±5 px per way, null given the same freedom) | 198 | **54.0%** | 55.2% | 41.2% | 50.0% |

Tolerant variant by class: trunk 71% (14 ways), primary 53% (15), tertiary 54% (153), secondary 43% (14).
Median uplift over null is only 1.04 (strict) / ≈1.12 (tolerant).

Reading:
- Allowing a ±5 px shift more than doubles detection, so **misalignment (or unmodelled road position error) accounts for much of the weak strict result**, but even then **no width bin reaches the 80% target**.
- Detection does **not** rise with assumed width (8–10 m is lower than 6–8 m), and almost all ways sit in one bin (174 of 198 in 6–8 m, because most widths are the class default). **Width and class are confounded; the data cannot isolate a width threshold.**
- Only 1 way is narrower than 6 m and none are 4–6 m, since minor roads were not downloaded.

**Answer:** the smallest reliably represented width is **not determined**. What the data does support: for roads in the 6–14 m range, **fewer than ~55% are individually detectable** with this crude statistic even after allowing positional slack. For a defensible number you need (a) the complete OSM set including minor roads, (b) widths measured on reviewed samples, and (c) a better-than-LoG detector (the U-Net itself, evaluated on reviewed tiles).

## 5. Validation strategy (proposal; nothing has been executed)

Principle: **three separate evaluations, never merged**, each on **independently reviewed
samples (30–50 locations each)**. OSM labels are used for training only and never to
score the model.

| # | Evaluation | Unit | Reference | Metrics |
|---|---|---|---|---|
| 1 | Road segmentation (per year) | pixels in reviewed 64×64-px windows | roads **digitised by a human** from the imagery plus a higher-resolution reference | precision, recall, F1, IoU; strict and ±1 px tolerant; reported per width stratum |
| 2 | Temporal road-network change (new / missing / modified) | change objects (connected components ≥ minimum size) | two reviewers classify model-proposed changes **and** a random set of windows for missed changes | object precision, recall, F1 (IoU on the pixel footprint); Wilson CIs |
| 3 | Surface indicators ("possible surface change") | road-corridor segments | reviewer marks visible surface tone/texture change | agreement precision/recall only; **no claim about condition, potholes or structure** |

Rules:
- **Spatial hold-out:** train on one part of the AOI, validate on another; reviewed windows are never used for training or threshold tuning.
- **Sample frame:** stratify by road width class and land cover (urban / peri-urban / rural); fixed seed; reviewers see crops with year labels hidden where possible, and mark `cloud/shadow/season/registration artifact` and `unclear` explicitly (unclear is excluded, and counted and reported).
- **Not every mask difference is construction.** Before a difference is called change: same-season composites, cloud/shadow masking (s2cloudless probability from raw data), a ±1 px registration tolerance (§2.4 supports this), a minimum object size, and a "needs review" state for low-confidence candidates.
- **Small-n honesty:** 30–50 windows give wide intervals; report n and CIs beside every number, and label results `measured (n=…)` vs `sample`.
- The blank sheet and crops are in `reports/feasibility/review_pack/` (15 of the target 40 locations; **superseded by `reports/review_pack_v2/`, see §10.8**). A scoring script that **refuses to compute any metric from unfilled rows** is the next deliverable.

## 6. What would make the dataset sufficient

1. **Raw Sentinel-2 L2A from Google Earth Engine or Copernicus Data Space**, same-season median composites for 2018 and 2024 built with identical processing. This fixes §2.2 (sharpness mismatch) and §2.3 (radiometry), gives B2/B3/B4/B8 and cloud/shadow probability, and is the **only route to credible surface indicators**.
2. **Complete OSM**: a Geofabrik/BBBike regional extract (reliable, no public-server queues), plus a historical snapshot (ohsome API or a 2018 Geofabrik archive) so mapping-date effects can be quantified. OSM "new roads" between snapshots mostly reflect mapping progress, not construction.
3. **A manually reviewed set (30–50 locations per evaluation)**, with a second reviewer on a subset to report agreement.
4. Accept the resolution limit: with 10 m pixels, roads under ~10 m wide are sub-pixel, so segmentation should be framed as **road-corridor / major-road presence**, and change as **corridor-scale (hundreds of metres) change**, not lane- or surface-level.

## 7. Decision gate

| Task | Verdict now | Gate to proceed |
|---|---|---|
| U-Net road segmentation | **Not yet feasible to claim.** Plausible for major roads at corridor scale on a single raw-band composite, unproven. | Steps 1–3 above, then a small pilot trained on a spatial split. |
| Temporal change detection | **Not feasible with EOX 2018 + 2024** (sharpness 35× gap, radiometric offset, no temporal labels). | Matched raw-band composites + OSM history + reviewed change samples. |
| Surface indicators | **Not feasible with EOX** (tone-mapped JPEG). | Raw reflectance bands. Even then: flagged "possible surface change" only. |

**No training should start until the gate for the first row is met.**
*(This §7 reflects the EOX-only run. See §8–§9 for the update after matched raw-band composites.)*

---

## 8. Update: matched raw Sentinel-2 composites from Earth Engine (2019 vs 2024)

Run date: 2026-12-01. Scripts: `07_gee_check.py`, `08_gee_download.py`, `09_gee_analysis.py`. Config: `configs/gee.yaml` (project `terravex-ee`). Numbers: `data/interim/gee_*.json`.

> **Still incomplete in this section:** the OSM input is the **same partial pull** as §3 (3/16 major chunks, no minor roads, no history), so every OSM-based number below (alignment, detectability) covers only the south-west part of the AOI, ~196–211 ways, and inherits §0's limits. The manual review pack was **not** regenerated (still 15 blank EOX crops). No change detection and no surface indicators were computed. No model metric exists.

### 8.1 Why 2019, not 2018
Sentinel-2 L2A scenes over the AOI, Jan–Mar:

| Year | Scenes | Median cloudy-pixel % |
|---|---|---|
| 2018 | **18** | 1.5 |
| 2019 | 37 | 0.05 |
| 2024 | 37 | 0.7 |

2018 has about half the scenes of the other two years (incomplete L2A coverage), so **2019 and 2024 were used**. All scenes fall in MGRS tile 43PGQ.

### 8.2 What was built
Identical processing for both years: `COPERNICUS/S2_SR_HARMONIZED`, scenes joined to `S2_CLOUD_PROBABILITY`, masked where cloud probability ≥ 40% or SCL class is shadow / medium-high cloud / cirrus / snow (3, 8, 9, 10, 11), per-pixel **median** of bands B2, B3, B4, B8, plus an `n_obs` (clear observations) QA band. Stored as uint16 = reflectance × 10,000.

- Grid: **5136 × 4254 px, 10 m, EPSG:32643 (UTM 43N), native, no resampling.**
- Download: 12 tiles per year (≤ 1500 px, ~22 MB each, under the 50 MB cap), **24/24 tiles, 0 failures**, mosaicked to `data/raw/s2raw_2019_JanMar.tif` and `s2raw_2024_JanMar.tif` (~155 MB each).
- Coverage: pixels with ≥ 1 clear observation 99.999% (2019) / 99.998% (2024); median clear observations per pixel **17 (2019) / 14 (2024)**; pixels with fewer than 3: 0.004% / 0.005%.
- Sanity check of values (median reflectance B2/B3/B4/B8): 2019 0.067 / 0.097 / 0.133 / 0.253; 2024 0.066 / 0.095 / 0.130 / 0.255. Band order and magnitudes are physically plausible and the two years agree closely.

### 8.3 Results, side by side with the EOX run

| Test | EOX composites (2018 vs 2024) | Raw composites (2019 vs 2024) |
|---|---|---|
| **Sharpness** (Laplacian variance / signal variance) | 444 vs 15,616 → **35× gap** | 7.595 vs 7.595 → **ratio 1.000** |
| Energy above 0.25 cycles/px | 0.28% vs 5.75% | 4.37% vs 4.43% |
| **Global radiometric shift** (later − earlier) | −31, −35, −39 grey levels (RGB) | B2 −0.0014, B3 −0.0033, B4 −0.0066, B8 −0.0020 reflectance |
| Per-band spread ratio (IQR, later/earlier) | not measured | 1.13, 1.08, 1.09, 1.06 |
| **Naive-difference noise floor** | 47.5% of pixels differ >20 grey levels after offset removal | 20.6% differ >0.03 reflectance; 7.8% >0.05 (7.1% after offset + spread matching: 21.4% / 7.1%) |
| …on OSM road pixels | 44.8% >20 grey levels | 12.8% >0.03 after matching |
| **Epoch registration** (p95 shift) | 3.7 m (<0.4 px) | luminance **0.8 m**, NIR **2.0 m** (≤ 0.2 px); median response 0.47 / 0.32 |
| **OSM→image offset** | 0/10 confident blocks per year | **0/9** confident blocks per year (peak z 1.5–3.9) |

Notes on each:
- **Sharpness:** the 35× gap is gone. I checked that the near-exact match is real and not an artefact: the two years are different images (pixel correlation 0.66, essentially no identical pixels), the per-quadrant ratios range 0.99–1.05, and blurring one image by 1.5 px drops the statistic from 7.6 to 0.38, so the metric is sensitive.
- **Radiometry:** the two composites are now close (median shifts ≤ 0.007 reflectance). The residual differences are not noise-free: about **7% of pixels still differ by more than 0.05 reflectance** between two matched dry-season composites. That mixes real land-cover change, crop/vegetation state, residual atmosphere and registration, so it is an **upper bound on naive-differencing false alarms, not an error rate**, and it means a plain mask or reflectance difference must not be read as road change.
- **Registration:** better than the EOX composites and well below a pixel, as expected for two composites of the same Sentinel-2 grid. An earlier run of this step reported "no usable blocks"; that was a unit bug on my side (a threshold written for 0–255 images skipped every 0–1 reflectance block), found and fixed (`analysis_scale_factor = 1000`) before these numbers were produced. Only corrected results are shown.
- **OSM alignment is still inconclusive.** Best shifts still scatter (2024: dx −4.5…+3, dy −5…+5.5 px; 2019: dx −6…+3, dy −3…+4.5 px; NIR similar) with no block reaching a distinct peak (z ≥ 5), even on much sharper imagery. So the limit is not imagery blur: it is the thin, narrow roads, the weak ridge detector, or OSM position error, and this method cannot say which.

### 8.4 Road detectability on raw bands (same method as §4; OSM partial)

| Image / variant | Ways | Detected overall | 6–8 m | 8–10 m | 10–14 m |
|---|---|---|---|---|---|
| 2024 luminance, strict | 196 | **19.4%** | 18.0% (172) | 23.5% (17) | 50.0% (6) |
| 2024 luminance, ±5 px tolerant | 196 | **46.9%** | 48.3% | 41.2% | 33.3% |
| 2019 luminance, strict | 196 | 11.2% | 11.6% | 0.0% | 33.3% |
| 2019 luminance, ±5 px tolerant | 196 | 34.7% | 34.9% | 23.5% | 66.7% |
| 2024 NIR, strict | 196 | 25.0% | 21.5% | 41.2% | 66.7% |
| 2024 NIR, ±5 px tolerant | 196 | 29.1% | 25.6% | 52.9% | 50.0% |

(Nominal false-positive rate 7.7%. EOX equivalents were 21.2% strict and 54.0% tolerant.)

- **Raw bands did not make roads easier to detect with this statistic** (2024 luminance 19.4% / 46.9% vs EOX 21.2% / 54.0%). NIR is not better overall.
- No bin between 6 and 10 m reaches the 80% target in any variant. Three variants print "smallest reliable width = 10–14 m"; that rests on **6 ways**, does not replicate across variants (2024 tolerant luminance: 33%), and should be **disregarded**.
- 2019 detects less than 2024, which is *consistent with* current OSM including roads built after 2019, but this is not shown by these data.
- **The smallest reliably represented road width remains not determined.** The limiting factors are unchanged: no minor roads downloaded, widths assumed, width confounded with class.

### 8.5 What this changes
- **Resolved:** the two blockers specific to EOX for temporal work: the 35× sharpness mismatch and the radiometric offset. Registration is also tighter. Surface-reflectance bands (B2/B3/B4/B8) and a per-pixel clear-observation count now exist.
- **Unchanged:** road visibility at 10 m is marginal for 6–10 m roads; OSM alignment is unknown; OSM data is partial with no history; nothing has been reviewed manually.
- **New caution for the secondary task:** reflectance/brightness/texture indicators are now computable, but inside a road corridor almost every pixel is a mixed pixel (§3.2) dominated by roadside land cover, and the matched-composite noise floor is ~7% of pixels above 0.05 reflectance. Any indicator must stay labelled **"possible surface change"**, and it cannot be validated without reviewed samples.

## 9. Updated decision gate

| Task | Verdict now | What still blocks it |
|---|---|---|
| U-Net road segmentation | **Imagery is adequate** (matched, sharp, cloud-masked, registered). **Labels are not**: OSM is 19% of the AOI for major roads, none for minor roads, alignment unknown, widths assumed. | Complete OSM extract (including minor roads); alignment resolved by visual review or a learned approach; a reviewed validation set. |
| Temporal change detection | **Imagery prerequisites now met** for 2019 vs 2024. **No temporal labels** and a ~7% (>0.05 reflectance) difference noise floor. | OSM history (or manually mapped change examples); same-season composites already built; reviewed change samples; cloud/shadow/season QA per candidate. |
| Surface indicators | **Computable in principle** (raw reflectance). **Not validated**, mixed-pixel dominated. | Reviewed samples; strict "possible surface change" labelling. |

**Overall: still not ready to train.** Remaining gate, in order: (1) complete OSM + a historical snapshot, (2) fill the review pack on the *new* composites (regenerate from `s2raw_*`, with true-colour and NIR panels), (3) only then a small spatial-split pilot. Training is not started.
*(§10 below supersedes the OSM-completeness part of this gate for major roads.)*

---

## 10. Update: complete major roads, training labels, split, and the training/change pipeline

Run date: 2026-12-01. Scripts `10`–`13`, `notebooks/train_unet_colab.ipynb`, `terravex/change.py`, tests. Numbers: `reports/training_data/*.json`.

> **Nothing here is an accuracy result.** No model has been trained (training is for Colab), no metric exists, and the Colab notebook and the change-detection script have **not been run on real model output**. Limits and assumptions are listed in §10.6.

### 10.1 Complete major roads from the PBF (replaces the 19% Overpass pull for these classes)
Source: `data/raw/southern-zone-261130.osm.pbf` (560 MB; **the file is named `-261130`, not `-latest`**; snapshot timestamp 2026-11-30 21:26 UTC; **current roads only, no history**).
Classes: motorway, trunk, primary, secondary, tertiary. **Link ramps and all minor classes (unclassified, residential, service, track) are excluded** by instruction.

| Class | Ways | km | `lanes=` used | class default used |
|---|---|---|---|---|
| tertiary | 3,039 | 2,623 | 12% | 87.5% |
| secondary | 1,074 | 572 | 32% | 66% |
| primary | 873 | 566 | 45% | 55% |
| trunk | 587 | 343 | 98% | 2% |
| motorway | 104 | 61 | 100% | 0% |
| **total** | **5,677** | **4,166** | | |

(The partial Overpass pull had 211 ways / 536 km.) 2,693 ways are `oneway`; 489 have a bridge/tunnel tag; **64 tunnel ways** are excluded from the labels. Fewer than 2% of ways in any class carry a `width=` tag, so **widths are assumptions** (median: tertiary 6.5 m, secondary 8 m, primary 10 m, trunk 6.5 m per carriageway, motorway 9.75 m).

### 10.2 Labels at 10 m aligned to the 2024 composite
5136 × 4254 px grid (same as the composite). Each way is buffered by half its assumed width (in true metres, UTM) and rasterised at 4× supersampling into fractional coverage.

| Quantity | Value |
|---|---|
| Road pixels (coverage ≥ 0.25) | 357,698 (**1.64%** of all pixels) |
| Ignored pixels (0 < coverage < 0.25, tunnels, < 3 clear obs) | 94,445 (0.43%) |
| Pixels touched by any road / ≥ 0.5 / ≥ 0.95 coverage | 451,040 / 234,799 / **5,095** |

- **Almost no pure road pixels**: only 5,095 pixels (about 1% of touched pixels) are ≥ 95% road, so the model learns mixed pixels.
- **Roads too narrow for 10 m:** share of road *length* with assumed width under 1 pixel (10 m): motorway 100%, secondary 99.7%, tertiary 99.9%, trunk 99.1% (per carriageway), primary 50.5%. Under 1.5 pixels: at least 99.6% in every class. These depend on the width assumptions (§10.6) but indicate that **nearly every labelled road is sub-pixel to about one pixel wide**.
- The 0.25 coverage threshold and the "ignore the ambiguous band" rule are **untuned design choices** (`configs/train.yaml`).

### 10.3 Image-label alignment on the complete roads: still inconclusive
29 blocks of 1024 px: **0 with a confident offset** (peak z 1.3–4.6, best shifts scatter −5…+6 px in x and −6…+5 px in y, median gain over zero offset 1.14×). Same conclusion as §3.3/§8.3, now on much more data: **label position is uncertain by up to several pixels** and no systematic offset can be corrected. **(Partly superseded by §11.2: pooled over tens of thousands of pixels, the NIR ridge shows a consistent zero offset, so this block-level, luminance-based test was underpowered and a poor instrument, not evidence of a large shift.)**
Eight overlay crops (`reports/training_data/alignment_checks/A1–A8.png`, true colour, NIR false colour, and true colour with the label) are provided for **your** visual review. I viewed two: in A1 the label follows a clear diagonal linear feature to within roughly 1–2 px; in A4 (dense peri-urban) I could not visually pick out the roads, so alignment is unverifiable there. This is a single informal impression, not a validation.

### 10.4 Tiles and the spatial split
256 × 256 px tiles, 20 × 16 whole tiles (a 16 × 158 px edge strip is discarded). Tiles are grouped into 4 × 4-tile blocks (20 blocks, about 10 km); **whole blocks** are assigned (seeded) to train / val / test = 14 / 3 / 3, requiring each val/test block to contain at least 1,500 road pixels. To prevent leakage, **train tiles touching a val/test tile (55) and val tiles touching a test tile (8) are dropped**. The guard was checked directly: 0 train tiles touch a val/test tile and 0 val tiles touch a test tile.

| Split | Tiles | Tiles with road | Road px | Road share of labelled px |
|---|---|---|---|---|
| train | 169 | 166 | 171,194 | 1.55% |
| val | 40 | 40 | 60,071 | 2.31% |
| test | 48 | 48 | 48,284 | 1.54% |

Normalisation (mean/std per band, **train tiles of 2024 only**): mean 0.068 / 0.098 / 0.129 / 0.249, std 0.028 / 0.033 / 0.052 / 0.054 (reflectance). `data/processed/tiles/*.npz` (98 MB) is what you upload to Drive.

### 10.5 What was built (not yet exercised on real predictions)
- **`notebooks/train_unet_colab.ipynb`**: U-Net, ResNet34 (ImageNet weights, first conv adapted to 4 bands), masked soft-Dice + masked BCE (ignore pixels excluded), geometric augmentation only, road-tile oversampling ×3, early stopping on validation F1, **threshold chosen on validation**, then **one** test report with strict and ±1 px relaxed precision/recall/F1/IoU and a tile-bootstrap interval (labelled optimistic). It prints a warning that the numbers measure agreement with OSM, not accuracy. **It has been syntax-checked only; it has not been run** (no Colab session here), so runtime problems (smp API, Drive paths, memory) are possible. It contains no metric values.
- **`terravex/change.py` + `scripts/13_change_detection.py`**: compare predicted 2019 and 2024 masks. A pixel is only a candidate if it is farther than 2 px from the other epoch's road, the other epoch is clearly absent (p ≤ 0.2), the blob is at least 12 px, and observation support is adequate. Candidates are typed `new_road`, `missing_road`, `modified_widening` (runs *along* an existing road) or `modified_narrowing`; a candidate that meets an existing road only at an end (spur, connection, lengthening) stays `new_road`/`missing_road` with a `connected_to_existing_road` flag. Output goes to `ml/outputs/` (never `web/public/`): candidate polygons, a v1-compatible centerline file, and a report. Everything is `needs_review`, `status: unvalidated_candidate`, `evaluation: not_measured`, `sample: false`.
- **Tests (`tests/test_change_logic.py`, 15 cases, all pass)** use **synthetic fixtures** only: they confirm the documented rules (a 1 px shift is not a change; a connected new spur is `new_road`, not "modified"; widening within the tolerance is invisible; tiny/low-confidence/low-support blobs are dropped; exports are labelled unvalidated). They say nothing about performance on real data.
- A **pipeline smoke test** on the real 5136 × 4254 grid with fake stand-in probabilities ran in about 12 s (fake inputs, deleted, results meaningless); it confirmed the script handles full-size rasters.

### 10.6 Limits and assumptions (all of these apply to anything the pipeline outputs)
1. **Labels are weak.** OSM widths are assumed (<2% of ways have a `width=` tag); positions are unverified (§10.3); the snapshot is **2026-11-30 while the imagery is Jan-Mar 2024 and 2019**, so roads built or mapped after the imagery date are labelled as road with no visible evidence, and 2019 labels are never used.
2. **Minor roads and ramps are not labelled**, so every unmapped small road is a "background" pixel the model is punished for finding. This biases the model towards major roads and lowers apparent precision.
3. **Very little training data**: 169 train tiles (about 11 million pixels, 171,194 road pixels), and 166 of 169 contain road, so the model sees almost no road-free scenes (forest, water, rural land with no major road).
4. **val/test are 40 and 48 tiles from 3 blocks each**: metrics will be noisy; the bootstrap treats correlated tiles as independent and is optimistic.
5. **Metrics in the notebook are agreement with OSM weak labels**, not independent accuracy. Independent accuracy needs the manually reviewed windows (30-50 locations per evaluation); the new review pack (§10.8) is built on the raw composites but none of it is filled in.
6. **Train 2024, apply to 2019:** assumes the matched composites are radiometrically comparable (measured median band shifts ≤ 0.007) and that road appearance did not change; prediction noise between years is not separated from real change.
7. **Detectability** of 6–10 m roads at 10 m remained marginal (§4, §8.4). The change script cannot see widening below about 2 px (20 m), and a difference of two predicted masks is a candidate, not a finding: at least about 7% of pixels differ by more than 0.05 reflectance between the two matched composites regardless of roads (§8.3).
8. **Surface indicators were not built** in this step (scope: roads and road change only); when built they must stay "possible surface change".
9. **Frontend:** the v1-compatible file sets `metadata.model = null` on purpose (no metric exists). `StatCards.tsx` reads `meta.model.iou`, which would throw on `null`, so **a small null guard is required in the frontend before this file can be loaded**; the sample files in `web/public/` were not touched.

### 10.7 Decision gate (updated)
| Gate | Status |
|---|---|
| Complete major-road labels | **Done** (5,677 ways) but weak, minor roads excluded |
| Image-label alignment | Pooled NIR test shows a **consistent zero offset** (§11.2); individual roads still unverified, so the A1–A8 review is still wanted |
| Training data + spatial split | **Done**, small, leak-checked |
| Model trained | **No** (Colab, not run) |
| Independent validation set | **Pack built and blank** (`review_pack_v2/`, §10.8); **not filled, nothing scored** |
| Change detection | Code written and logic-tested on synthetic data; **no real output exists** |


### 10.8 Review pack v2 (built on the raw composites; blank)
`reports/review_pack_v2/` replaces the first (EOX, 15-window) pack, which is kept as `review_pack_eox_SUPERSEDED/`. **Every reviewer field is empty, nothing is scored, and no metric comes from it yet.**

- **Independence:** all 80 windows are drawn only from the 3 held-out **test blocks** (verified: every window's tile has split = test; 0 overlapping windows within a frame). Reviewed windows must never be used for training or tuning.
- **Segmentation + alignment frame (40 windows, 640 m):** 8 each for motorway+trunk, primary, secondary, tertiary, and **no mapped major road** (849 candidate windows existed for that stratum). Panels: 2024 true colour, 2024 NIR false colour, 2024 true colour with the OSM label. A purposive stratified sample: report per stratum.
- **Change-scan frame (40 windows, 960 m):** drawn **without any model or OSM**, stratified by radiometric difference between the years (a model-free measure): 137 non-overlapping candidate windows, of which 35 are `high_difference` (top quartile; 20 sampled, inclusion probability 0.571) and 102 `low_difference` (20 sampled, inclusion probability 0.196). The probabilities are stored so estimates can be weighted. Panels: 2019 and 2024, true colour and NIR false colour, with the same colour stretch for both years.
- **QGIS:** `windows.geojson` has all 80 window outlines for anyone who wants to digitise road centrelines (required for pixel-level IoU/F1; the categorical answers give visibility, alignment offset and unmapped-road rates, not IoU).
- **Two informal observations from looking at two generated images (not findings):** in S01 a clearly visible highway has the label running along its upper edge, possibly ~1 px north of the road centre; in C01 the 2019 image shows a dry lake bed with a track on it and 2024 shows it flooded, so a naive comparison would call the track a missing road. That is exactly the water/season artifact the `cloud_shadow_season_artifact` column and the "only road changes count" rule are for.
- **Limits:** 40 windows per frame give wide uncertainty; the change frame will hold few true road changes, so change recall will be poorly estimated until more windows are reviewed; only 3 blocks; roads under ~10 m may be invisible to every reviewer; a third frame (model-proposed changes plus random controls) is needed to measure change-detection precision and cannot be built until a model exists. A scoring script that refuses unfilled rows is not written yet.


---

## 11. Diagnosis of the first Colab run (test F1 0.039)

Run date: 2026-12-01. Scripts `15`–`18`, `notebooks/train_unet_v2_colab.ipynb`, `tests/test_notebook_v2.py`. Numbers: `reports/training_data/{diagnosis,shift_probe,baseline_floor,tiles_v2_report}.json`.

> **No accuracy is claimed here.** The v2 notebook has **not been run** (Colab-only; nothing was trained locally), so there is **no validation F1 for any v2 variant yet**. Everything below is a diagnostic about the v1 run and about the data. The v1 training logs were not available to me, so the cause of the v1 failure is an inference from the evidence below, not a certainty.

### 11.1 Reported v1 result in context
Test F1 0.039, precision 0.025, recall 0.092, relaxed F1 0.087. The test base rate of road pixels is 1.54%, so precision is **1.6× the base rate**. The model flagged about 5.7% of pixels as road; **random guessing at that prediction rate scores F1 ≈ 0.024**. The network was barely above chance.

### 11.2 What was checked, and what it showed
| Check | Result |
|---|---|
| D1: the v1 `.npz` files (what Colab read) vs the rasters they were cut from | **0 mismatches** in 257 tiles (image, label and georeference) |
| D2: labels re-derived from the OSM vectors using each tile's own georeference vs the stored labels | **identical** (min IoU 1.0 over 40 tiles; empty tiles scored as agreement) |
| D3: orientation hypotheses (identity, transpose, flips, rotations) on the luminance ridge | identity is highest (lift 1.023 vs 0.995–1.014): **no orientation bug** (all lifts are close to 1.0, i.e. a weak signal) |
| Shift probe: ridge response at the label shifted by (dx, dy), pooled per split and label set | **The NIR ridge peaks at (0, 0) in all six groups** (train/val/test × all-classes / motorway-trunk-primary): lift at 0 of 1.20 / 1.17 / 1.29 (all) and 1.59 / 1.46 / 1.88 (mtp), peak z 3.6–7.9. The luminance ridge scatters (peaks at (3,−2), (−1,−8), (−2,3), (−4,4), …, peak z 1.9–2.7): a noisy detector, **no consistent shift** |
| D4: normalisation | train mean/std per band are 0/1 with no NaN/inf, as intended. **Val is spectrally shifted** from train (normalised band means +0.45 / +0.38 / +0.26 / +0.01, std up to 1.27); test is close to train |
| D5: univariate AUC on val (0.5 = no signal) | all classes: NIR **0.32** (road is darker in NIR), NDVI 0.36, local std 0.64, NIR ridge 0.57, luminance 0.54. Motorway/trunk/primary: NIR **0.13**, NDVI 0.16, NIR ridge 0.67 |
| D6: F1 of a *perfect* detector that is k px off the label | k = 1: strict **0.55** (relaxed 1.00); k = 2: 0.32 (0.79); k = 3: 0.25 (0.55); k = 4: 0.20 (0.44) |
| D7: v1 training budget | 169 train tiles / batch 16 = **10 optimizer steps per epoch**, at most 600 steps, **as few as 130 before early stopping** (patience 12), checkpoint chosen by val F1 at a **fixed threshold 0.5** |
| Single-feature floor (one NIR threshold chosen on train, applied once to val; **diagnostic, agreement with OSM, not accuracy**) | all classes: val F1 **0.136** (P 0.095, R 0.239; chance at that rate 0.033). Motorway/trunk/primary: val F1 0.130 (P 0.074, R 0.545; chance 0.008). NDVI and local-std rules score lower. |

**Caveat on comparing numbers:** the floor is a *validation* score and v1's 0.039 is a *test* score; the splits differ in base rate (2.3% vs 1.5%) and spectral character, so this is a rough comparison, not a controlled one. The test split was deliberately not used for the floor.

### 11.3 Conclusions (ranked by evidence)
1. **The data pipeline is not broken and the labels are not shifted or rotated.** Files match rasters, labels match vectors, orientation is right, and a pooled NIR test shows a consistent zero offset. This **corrects my earlier caution** (§3.3, §8.3, §10.3): that block-level luminance test could not detect an offset that the pooled NIR test resolves at 0 px (to the 1 px grid). Individual roads are still unverified (A1–A8).
2. **v1 was most likely under-trained and badly stopped.** The labels carry learnable signal (a one-threshold NIR rule beats the network several-fold), yet the network was near chance. The budget arithmetic (at least 130 steps, at most 600) and the F1-at-0.5 checkpoint rule fit that: F1 at 0.5 stays at 0 while a network is still under-confident on a 1.5% class, so "best" can be epoch 1 and the 12-epoch patience then ends the run. **This is an inference**: I do not have the v1 curves.
3. **Even a good run will score low in strict F1.** Roads are sub-pixel to ~1 px wide (§10.2), the positive class is 1.5% of pixels (0.4% for motorway/trunk/primary), and a perfect detector 1 px off scores only 0.55 strict. Compare **relaxed** F1 and **average precision**; do not expect strict F1 near 1.
4. **Val is not like train** (brighter), so val numbers may not transfer to test or to new areas.
5. NIR carries most of the signal (roads are dark in NIR; AUC 0.13 for the highway set), so the 4-band input matters; the ImageNet RGB weights help only indirectly.

### 11.4 What was built for v2 (not yet run)
- **`scripts/15_make_tiles_v2.py` → `data/processed/tiles_v2/`**: **581 overlapping train windows** (stride 128; v1 had 169) with a verified gap of at least 256 px to every val/test tile (brute-force leak check passed); val/test tiles identical to v1. Two label sets in every file: `y_all` (motorway–tertiary) and `y_mtp` (motorway/trunk/primary positives; **secondary and tertiary pixels are ignored, not background**). Positive share of labelled pixels: `y_all` 1.56% (train), 2.31% (val); `y_mtp` 0.43% (train), 0.45% (val). Train windows overlap each other by 50%, so they are not independent samples.
- **`notebooks/train_unet_v2_colab.ipynb`** (generated by `make_notebook_v2.py`): ImageNet-pretrained ResNet34 (4-band), overlapping tiles with the 8 flips/rotations, **positive-class weighting** (pos_weight = min(sqrt(neg/pos), 30), untuned), **1 px label dilation on training targets only** (evaluation uses the original labels), batch-level Dice, up to ~4,500 steps, **checkpoint and early stopping on validation average precision**, and **two mandatory gates** before any variant trains: a data sanity check with a visual overlay, and an **overfit-8-tiles test** (must reach F1 ≥ 0.8; if the loss is still falling it tells you to extend the run, if it barely moves it flags a pipeline bug). Variants: **A** all classes with dilation, **B** motorway/trunk/primary only with dilation, **C** (optional ablation) all classes without dilation. For each it reports val AP, val best-threshold F1 (strict and 1 px relaxed), precision, recall, predicted share, and the **chance F1 at the same predicted share**, and warns when F1 is under 2× chance. **The test split is not evaluated** (`RUN_TEST = False`).
- **Testing:** `tests/test_notebook_v2.py` runs the notebook's own loss/metric/gate/training functions on **synthetic** data (7 tests pass: perfect predictions score 1.0, random ones sit near chance, a 1 px shift hurts strict but not relaxed F1, ignored pixels do not affect the loss, and the gate and training path run end to end). It used CPU PyTorch with random weights and a few discarded optimizer steps: **a code-path check, not training**. The real Colab run is still untested.

### 11.5 Limits that remain
- The **val F1 for variants A and B does not exist yet**; the notebook produces it. The "best-threshold F1" it reports is chosen on the same validation tiles (optimistic) and measures agreement with OSM weak labels, **not accuracy**.
- Val is 40 tiles from 3 blocks and spectrally different from train.
- Roads under ~10 m are sub-pixel: absolute strict F1 will stay low even if training is fixed.
- Motorway/trunk/primary has only 11,468 val and 11,992 test positive pixels, so its metrics will be very noisy.
- The 8-tile gate threshold (F1 ≥ 0.8 within 600 steps) is a judgement call, not a calibrated criterion.


---

## 12. Change detection run on real model output (2019 vs 2024, variant B)

Run date: 2026-12-01. Inputs: `ml/outputs/prob_2019.tif`, `prob_2024.tif` (uint8 probability maps from the Colab run), `threshold_v2.json` (`variant: B_mtp_dilate1`, `threshold: 0.328`; it contains **no metrics**). Scripts: `13_change_detection.py`, `19_export_predicted_roads.py`. Outputs in `ml/outputs/`: `changes_polygons.geojson`, `changes_lines_v1compat.geojson`, `change_report.json`, `roads_predicted.geojson`.

> **No accuracy is claimed.** The "test F1 0.429" you reported for variant B is **agreement with OSM labels on held-out tiles** (OSM = weak labels). It is stored in the output metadata as a caveated reference (`source: reported by the user; not verified by the scripts in this repo`). It says nothing about whether these candidates are real changes. Every candidate is `needs_review: true`.

### 12.1 What came out
Tolerance 2 px, minimum 12 px, other epoch must be ≤ 0.2 (details in `configs/train.yaml`). **312 candidates**:

| Type | Count | ≈ km | With any warning flag | Without a flag |
|---|---|---|---|---|
| new road | 197 | 128.9 | 179 | 18 |
| missing road | 58 | 20.7 | 58 | 0 |
| modified: widening | 41 | 5.2 | 40 | 1 |
| modified: narrowing | 16 | 1.9 | 16 | 0 |

Flag counts (a candidate can carry several): road-like line already visible in the other year 164 / 51 / 34 / 15 (new / missing / widening / narrowing); water-level change 6 (all new); field or crop edge 13 / 3 / 1 / 1; not linear (short or compact) 94 / 28 / 30 / 12; **OSM (2026) shows a road where a "missing" road was claimed: 37 of 58 missing and 12 of 16 narrowing**; cloud/haze/shadow **0** (my heuristic never fired; that does not mean there are no clouds or shadows, only that the median composites are clean by that test).

### 12.2 Year bias, and how unstable the list is
The model was trained on 2024 and applied to 2019. It predicts **0.66% of pixels as road in 2024 but only 0.42% in 2019 (1.57×)**: plainly visible roads in 2019 are missed by the 2019 map and then appear as "new". A sensitivity run (counts only, not exported) lowers the 2019 threshold to 0.024 so that 2019 predicts as much road as 2024:

| | new | missing | widening | narrowing | total |
|---|---|---|---|---|---|
| as exported (same 0.328 threshold both years) | 197 | 58 | 41 | 16 | 312 |
| 2019 threshold lowered to equalise road share | 166 | 183 | 37 | 55 | 441 |

New candidates fall by only 16% while missing candidates triple. **The total barely changes but its makeup flips with one threshold choice, so the candidate list reflects prediction noise at least as much as real change.**

### 12.3 Informal visual check (one reviewer, 9 candidates; not a validation)
I rendered 2019 and 2024 true-colour crops for the highest-scoring candidates and a few flagged ones:
- **CAND-0006, 0007, 0012, 0015 and 0052** (highest-scoring "new roads", all unflagged at the time I viewed them): in each, a road or track is **already visible in 2019** at the same place. 0052 is a 5 km east–west road through a town, 100% on an OSM-mapped major road. These are model misses in 2019, not construction.
- **CAND-0023:** a faint track is already visible in 2019; ambiguous, possibly widened. **CAND-0041:** ambiguous; it may be a new lane through a built-up area.
- **CAND-0036 (flagged water/field)** is a field edge next to a crop that is green in 2024 and bare in 2019: flags correct. **CAND-0240 (missing, flagged OSM-2026)** is a road clearly visible in both years: flag correct.
**None of the nine looked like a convincing new road.** The sample is small, picked from the top of the score ranking, and judged by one person, so it indicates a strong risk, not a false-positive rate.

### 12.4 How the flags were developed (and why they are not validated)
The first version of the flags (water, cloud, field, shape, OSM-2026 contradiction) missed the dominant failure above. After viewing the examples I added **"road-like line already visible in the other year"** (|contrast against the 3–12 px surroundings| ≥ 5% in NIR or brightness in the epoch where the model said "no road", at least half as strong as in the other epoch), first dark-only, then symmetric, because a pale track is also a road. The unflagged set shrank from 41 to 19 candidates. **That flag was designed and adjusted looking at the very examples above, so those examples cannot be used to judge it, and its 5% / 0.5 thresholds are untuned.** All flag thresholds are assumptions. A flag means "check this first"; the absence of a flag does **not** mean a candidate is real (several unflagged ones above were not).

### 12.5 Predicted-road layer
`roads_predicted.geojson`: 494 centerlines vectorised from the predicted masks (about 152 km predicted in both years, 127 km in 2024 only, 21 km in 2019 only). The model learned **only motorway/trunk/primary**; secondary and tertiary roads were ignored in training, so most smaller roads are absent. Only 2019 and 2024 were observed, so "2024 only" lines are drawn in 2024 only, "2019 only" in 2019 only, and "both" in 2019–2024.

### 12.6 What this means
Treat the output as a **review queue, not a result**. To get a meaningful change signal the likely next steps are (not done): train with 2019 imagery too (needs 2019-era labels, i.e. OSM history), calibrate or ensemble the per-year predictions, and **measure candidate precision with a third review frame** (model-proposed candidates plus random controls) filled in by humans. Until then, any count in the app is a count of candidates.

### 12.7 Website wiring
`web/public/changes.geojson` and `roads.geojson` are now the model candidates and predicted roads. The previous invented data is kept in `web/public/sample/` (still `sample: true`) and is used **only** if the real files cannot be loaded, with a red "SAMPLE DATA" tag. In the app: an amber banner "Model candidates, unreviewed · no accuracy measured · expect many false positives"; layer names "Predicted roads (model)" / "Change candidates (unreviewed)"; the list is titled "Model candidates" with a ⚠ on flagged items and a "hide flagged" switch; the card shows "Model score (uncalibrated)", the flag reasons in plain language, and notes that its crops are EOX display composites, not the model's input; the stat cards say "Change accuracy: Not measured" and show the 0.43 only as "Road model vs OSM, agreement, not accuracy"; exports are labelled unreviewed. **Not verified in a browser** (no dev server was started); type-check, lint and production build pass, and the JSON was checked against the fields the UI reads (0 violations).
