# TERRAVEX manual review pack (v2, raw Sentinel-2 composites)

**This pack is blank.** Nothing has been pre-judged. It is the only legitimate source of
independent accuracy numbers for the project. Metrics computed from OSM agreement (e.g. the Colab
notebook) are *not* accuracy.

Imagery: Jan-Mar median composites of Sentinel-2 L2A, **2019 and 2024**, 10 m pixels. Panels:
**true colour** (R=B4, G=B3, B=B2) and **NIR false colour** (R=B8, G=B4, B=B3: vegetation is red, water
is black/dark, built-up is cyan/grey, bare soil is pale). The same colour stretch is used for both years,
so a brightness difference between years is real, not a display artefact. The scale bar is 200 m.

## Independence rules (please follow)
1. All windows come from the **held-out test blocks**. Never use these windows to train the model, tune the threshold, or tune any parameter.
2. Judge **before you look at the overlay.** In the segmentation images the third panel shows the OSM label in red; decide what you see in panels 1 and 2 first.
3. Fill what you can; **leave a cell blank or write `unclear` rather than guess.** Unclear rows are reported, not hidden.
4. For a second reviewer: copy the CSV to `…_reviewer2.csv`, fill it **without seeing the first reviewer's answers**, and use a different `reviewer` tag.
5. A window you cannot judge because of cloud, shadow, haze or a seasonal change that hides the area: set `cloud_shadow_season_artifact = yes`.

## 1. Segmentation + alignment: `review_sheet_segmentation.csv` (40 windows, 640 m)
Images: `segmentation/S01.png …`. Left to right: 2024 true colour, 2024 NIR false colour, 2024 true colour with the OSM label (red outline).
Eight windows per stratum: motorway+trunk, primary, secondary, tertiary, and **no mapped major road** (to find unmapped roads). It is a stratified purposive sample: report results per stratum, not as one population number.

| Column | Fill with | Meaning |
|---|---|---|
| `road_visible_2024` | `yes` / `partial` / `no` / `unclear` | Can you see the road the window is centred on, in panels 1-2? (leave blank for the "no mapped major road" windows) |
| `osm_label_aligned` | `yes` / `offset` / `no_road_there` / `unclear` | After looking at panel 3: does the red outline sit on that road (within about 1 px)? |
| `offset_px_x`, `offset_px_y` | number | If `offset`: how far the visible road centre is from the label, in 10 m pixels; **+x = east (right), +y = south (down)**. Estimate; half pixels are fine. |
| `unmapped_major_road_visible` | `yes` / `no` | A road wider than about 10 m visible in the window that the red outline does **not** cover (for "no mapped major road" windows: any such road) |
| `unmapped_minor_road_visible` | `yes` / `no` / `unclear` | Any thinner road/track visible without a label (expected to be common: minor roads are not in the labels) |
| `cloud_shadow_season_artifact` | `yes` / `no` | Anything that makes this window unreliable |
| `reviewer`, `notes` | text | Initials; anything unusual |

What these answers give: how often OSM major roads are visible at 10 m, how often the label is aligned and by how many pixels (this settles the alignment question the automatic test could not), and how often visible roads are missing from the labels.
**Pixel-level IoU/F1 for road segmentation needs a human to digitise the roads.** `windows.geojson` contains all 80 window outlines (EPSG:4326) so you can load them in QGIS and draw road centrelines per window if you want that stronger reference; the categorical answers above do not give IoU.

## 2. Change scan: `review_sheet_change.csv` (40 windows, 960 m)
Images: `change/C01.png …`, a 2x2 grid: top row true colour (2019 | 2024), bottom row NIR false colour (2019 | 2024). **No model and no OSM were used to choose or draw these windows.**
Windows are stratified by how much the two years differ radiometrically (`high_difference` / `low_difference`); `inclusion_probability` is stored so estimates can be weighted later. Do not drop windows because they look boring: no-change windows are needed.

| Column | Fill with | Meaning |
|---|---|---|
| `change_present` | `yes` / `no` / `unclear` | Is there a **road** change between 2019 and 2024 in the window? |
| `change_type` | `new_road` / `missing_road` / `modified_widening` / `modified_narrowing` / `multiple` | Only if `change_present = yes`. `new_road`: a road present in 2024 and not 2019 (including one that joins an existing road or lengthens one). `modified_widening/narrowing`: the same road clearly wider/narrower. |
| `road_visible_both_years` | `yes` / `partial` / `no` | Whether the roads in the window can be seen in both years at all |
| `cloud_shadow_season_artifact` | `yes` / `no` | Haze, shadow, water level, crop/vegetation state or anything else that could fake or hide a change |
| `confidence` | `high` / `medium` / `low` | Your confidence in `change_present` |
| `reviewer`, `notes` | text | Initials; describe non-road changes here |

**Only road changes count.** A difference in water level, fields, vegetation, buildings, shadows or bare soil is **not** a road change: answer `no` for the road and describe it in `notes`. Similarly, a road that is hidden or revealed by water or vegetation is `unclear`/`artifact`, not new or missing.

## Limits of this pack (stated up front)
- 40 windows per frame give wide uncertainty intervals; the change frame will contain few true road changes (expect a small number), so recall for changes will be poorly estimated until more windows are reviewed or model candidates are added.
- Windows come from only 3 geographic blocks.
- Reviewers see only 10 m imagery. Roads under about 10 m wide may be invisible to everyone; "not visible" is then a finding about the imagery, not about the road.
- The reviewer is not an oracle either; this is why a second reviewer on a subset is asked for.
- After a model exists, a **third frame** (model-proposed changes plus random controls) should be added to measure change-detection precision; it cannot be built yet.

`pack_meta.json` records the seed, strata, population sizes and inclusion probabilities.
