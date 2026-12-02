"""Compare two predicted road-probability rasters and propose new / missing / modified road areas.

IMPORTANT: this is a HEURISTIC comparison of model outputs. Every parameter is an untuned
assumption, nothing here is validated, and every result is a CANDIDATE that needs review.
A difference between two predicted masks is not proof of construction: it can come from
prediction noise, registration error (<~0.2 px measured between the composites, but the model
is not shift-invariant), residual season/atmosphere differences, shadows, or a model trained
on 2024 only being applied to 2019.

Design to avoid treating every mask difference as a change:
  * tolerance: a pixel is "new" only if it is farther than `tol_px` from any 2019 road pixel
  * hysteresis: the OTHER epoch must be clearly absent (p <= p_absent), not merely below threshold
  * minimum size: components smaller than `min_px` are discarded
  * validity: components over pixels with too few clear observations are dropped / flagged
  * everything is flagged `needs_review`
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class Params:
    thr: float = 0.5            # "road present"
    thr_old: float | None = None  # optional separate threshold for the earlier epoch (sensitivity check for year bias); None = thr
    p_absent: float = 0.2       # other epoch must be at or below this
    tol_px: int = 2
    min_px: int = 12
    min_valid_fraction: float = 0.5   # drop components with less valid support than this
    weak_score: float = 0.3     # below this a component is flagged weak
    along_ratio: float = 0.5    # contact pixels / candidate length at or above this => widening/narrowing, not a new/missing road


def _disk(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    return (cv2.dilate(m, _disk(r)) > 0) if r > 0 else m.astype(bool)


def main_path(mask: np.ndarray) -> list[tuple[int, int]]:
    """Longest path (by graph diameter, 2 BFS passes) through the skeleton of a binary mask.
    Branches are dropped, so this is an APPROXIMATE centerline."""
    sk = skeletonize(mask)
    pts = np.argwhere(sk)
    if len(pts) == 0:
        return []
    if len(pts) == 1:
        return [tuple(pts[0])]
    index = {tuple(p): i for i, p in enumerate(pts)}
    nb = [[] for _ in pts]
    for i, (r, c) in enumerate(pts):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and (r + dr, c + dc) in index:
                    nb[i].append(index[(r + dr, c + dc)])

    def bfs(src):
        par, order, q = {src: -1}, [src], [src]
        for u in q:
            for v in nb[u]:
                if v not in par:
                    par[v] = u; q.append(v); order.append(v)
        return par, order

    # largest connected piece
    seen, best = set(), []
    for s in range(len(pts)):
        if s in seen:
            continue
        _, comp = bfs(s)
        seen.update(comp)
        if len(comp) > len(best):
            best = comp
    a = bfs(best[0])[1][-1]
    par, order = bfs(a)
    b = order[-1]
    path, u = [], b
    while u != -1:
        path.append(tuple(pts[u])); u = par[u]
    return path


def path_length_px(path: list[tuple[int, int]]) -> float:
    return float(sum(np.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]) for i in range(len(path) - 1)))


def detect_changes(p_old: np.ndarray, p_new: np.ndarray, valid: np.ndarray, prm: Params, indicators: dict | None = None):
    """Return (labels, comps). `labels` is an int32 raster of component ids (0 = none).
    Each comp dict: id, type, area_px, score, qa_flags, path (list of (row, col)), plus
    optional per-component indicator means (descriptive only)."""
    # Memory-lean: probabilities may be uint8 (0-255); intermediates are built one at a time and freed.
    sc = 255.0 if p_old.dtype == np.uint8 else 1.0
    thr, pab = prm.thr * sc, prm.p_absent * sc
    thr_old = (prm.thr_old if prm.thr_old is not None else prm.thr) * sc
    m_old, m_new = p_old >= thr_old, p_new >= thr
    H, W = p_old.shape
    labels = np.zeros((H, W), np.uint16)
    comps, nid = [], 0
    for kind in ("new", "missing"):
        if kind == "new":
            core = m_new & ~dilate(m_old, prm.tol_px) & (p_old <= pab)
            other_epoch = m_old
        else:
            core = m_old & ~dilate(m_new, prm.tol_px) & (p_new <= pab)
            other_epoch = m_new
        n, lab, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8, ltype=cv2.CV_16U)
        if n >= 65535:  # more components than a 16-bit label can hold: fall back to 32-bit
            n, lab, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
        del core
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < prm.min_px:
                continue
            x, y, w, h = (int(stats[k, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            mg = prm.tol_px + 2
            r0, r1, c0, c1 = max(0, y - mg), min(H, y + h + mg), max(0, x - mg), min(W, x + w + mg)
            comp = lab[r0:r1, c0:c1] == k
            vfrac = float(valid[r0:r1, c0:c1][comp].mean())
            if vfrac < prm.min_valid_fraction:
                continue
            path = [(r + r0, c + c0) for r, c in main_path(comp)]
            # How much of the candidate lies beside the OTHER epoch's road? A strip running ALONG an
            # existing road (contact ~ its whole length) is a widening/narrowing; a candidate that only
            # meets the road at one end (a spur, a connection, a lengthening) is still a new/missing road,
            # because nearly every real new road is connected to the existing network.
            near_other = dilate(other_epoch[r0:r1, c0:c1], prm.tol_px + 1)
            contact_px = int((comp & near_other).sum())
            contact_ratio = contact_px / max(path_length_px(path), 1.0)
            along = contact_ratio >= prm.along_ratio
            if kind == "new":
                ctype = "modified_widening" if along else "new_road"
                score = float(p_new[r0:r1, c0:c1][comp].mean() - p_old[r0:r1, c0:c1][comp].mean()) / sc
            else:
                ctype = "modified_narrowing" if along else "missing_road"
                score = float(p_old[r0:r1, c0:c1][comp].mean() - p_new[r0:r1, c0:c1][comp].mean()) / sc
            flags = []
            if contact_px > 0 and not along:
                flags.append("connected_to_existing_road")
            if vfrac < 1.0:
                flags.append("partly_low_observation_support")
            if y == 0 or x == 0 or y + h >= H or x + w >= W:
                flags.append("touches_raster_edge")
            if score < prm.weak_score:
                flags.append("weak_score")
            nid += 1
            if nid >= 65535:
                raise RuntimeError("more than 65,534 candidates: raise min_component_px or the threshold; the output would be unusable anyway")
            labels[r0:r1, c0:c1][comp] = nid
            rec = {"id": nid, "type": ctype, "area_px": area, "score": score, "valid_fraction": vfrac, "qa_flags": flags, "path": path}
            if indicators:
                for name, arr in indicators.items():
                    rec[name] = float(arr[r0:r1, c0:c1][comp].mean())
            comps.append(rec)
    return labels, comps


# ---- false-positive heuristics --------------------------------------------------------------------------------
# ALL thresholds below are untuned assumptions. A flag means "look at this first", not "this is wrong";
# a candidate WITHOUT flags is not confirmed either. None of this has been validated.
SUSPECT_FLAGS = ("road_like_signal_in_both_years", "possible_water_level_change", "possible_cloud_haze_or_shadow", "possible_field_or_crop_edge", "not_linear", "osm_2026_shows_road_here")


def annotate_flags(comps, labels, get_ctx, px_m: float, water_ndwi: float = 0.15):
    """Add `suspect_flags`, `info_flags`, `osm_major_overlap` and a few context numbers to each candidate.

    get_ctx(r0, r1, c0, c1) must return arrays for that window: ndwi0, ndwi1, dndvi, dlum, nobs_min, osm (bool).
      water level   : water (NDWI > water_ndwi) appears/disappears within 4 px of the candidate (>= 15% of
                      those pixels) or >= 30% of the candidate itself is water in either year (shoreline shift,
                      flooded/dry lake bed: the classic false 'road' change)
      cloud/shadow  : fewer than 6 clear observations on average, or the candidate's brightness change differs from
                      its 3-12 px surroundings by more than 0.06 reflectance (a local brightness jump the
                      surroundings do not share looks like residual cloud, haze or shadow)
      field/crop    : the surroundings (3-12 px ring) changed a lot in NDVI (mean |dNDVI| >= 0.15): crop state,
                      ploughing, harvest or a land-cover boundary, not a road
      not_linear    : path length / sqrt(area) < 2.5 (compact blob, roads are elongated)
      OSM 2026      : a 'missing' candidate that lies on a mapped major road (the road exists in OSM today)
      both years    : if the candidate contrasts with its 3-12 px surroundings (|relative difference| in NIR or brightness >= 5%)
                      in the epoch where the model said 'no road', and at least half as strongly as in the other epoch, a
                      line-like feature was already there: most likely a model miss / year bias, not a change.
                      (Found necessary by eye: the top-scoring unflagged candidates were roads/tracks visible in both years.
                      A field edge present in both years is flagged too, which is also correct: it is not a new road.)
    """
    import math

    from scipy import ndimage

    objs = ndimage.find_objects(labels)
    H, W = labels.shape
    M = 16
    for c in comps:
        sl = objs[c["id"] - 1]
        if sl is None:
            c.update(suspect_flags=[], info_flags=[], osm_major_overlap=None)
            continue
        r0, r1 = max(0, sl[0].start - M), min(H, sl[0].stop + M)
        c0, c1 = max(0, sl[1].start - M), min(W, sl[1].stop + M)
        comp = labels[r0:r1, c0:c1] == c["id"]
        ctx = get_ctx(r0, r1, c0, c1)
        near, ring = dilate(comp, 4), dilate(comp, 12) & ~dilate(comp, 3)
        suspect, info = [], []
        w0, w1 = ctx["ndwi0"] > water_ndwi, ctx["ndwi1"] > water_ndwi
        frac_changed = float((w0 ^ w1)[near].mean())
        frac_water = float((w0 | w1)[comp].mean())
        if frac_changed >= 0.15 or frac_water >= 0.30:
            suspect.append("possible_water_level_change")
        nobs = float(ctx["nobs_min"][comp].mean())
        dl = ctx["dlum"]
        dl_contrast = float(dl[comp].mean() - dl[ring].mean()) if ring.any() else 0.0
        if nobs < 6 or abs(dl_contrast) > 0.06:
            suspect.append("possible_cloud_haze_or_shadow")
        ring_dn = float(np.abs(ctx["dndvi"][ring]).mean()) if ring.any() else 0.0
        if ring_dn >= 0.15:
            suspect.append("possible_field_or_crop_edge")
        lin = path_length_px(c["path"]) / math.sqrt(max(c["area_px"], 1))
        if lin < 2.5:
            suspect.append("not_linear")
        # |contrast| against the 3-12 px surroundings, in NIR and in brightness (a road can be darker OR brighter
        # than its surroundings, e.g. a pale track), taking the stronger of the two
        rel = lambda n: float(abs(n[ring].mean() - n[comp].mean()) / (n[ring].mean() + 1e-6)) if ring.any() else 0.0
        rel0 = max(rel(ctx["nir0"]), rel(ctx["lum0"]))
        rel1 = max(rel(ctx["nir1"]), rel(ctx["lum1"]))
        appears = c["type"] in ("new_road", "modified_widening")           # road should exist in 2024 and NOT in 2019
        r_exist, r_absent = (rel1, rel0) if appears else (rel0, rel1)       # signal where it should exist / where it should be absent
        if r_absent >= 0.05 and r_absent >= 0.5 * r_exist:
            suspect.append("road_like_signal_in_both_years")
        ov = float((dilate(ctx["osm"], 2) & comp).sum() / max(comp.sum(), 1))
        if c["type"] in ("missing_road", "modified_narrowing") and ov >= 0.5:
            suspect.append("osm_2026_shows_road_here")
        if c["type"] in ("new_road", "modified_widening") and ov >= 0.5:
            info.append("matches_osm_major_road")
        c.update(suspect_flags=suspect, info_flags=info, osm_major_overlap=round(ov, 3),
                 context={"water_changed_fraction_near": round(frac_changed, 3), "water_fraction_of_candidate": round(frac_water, 3), "mean_clear_obs": round(nobs, 1),
                          "brightness_change_vs_surroundings": round(dl_contrast, 3), "surroundings_mean_abs_dndvi": round(ring_dn, 3), "linearity": round(lin, 2),
                          "nir_darkness_2019": round(rel0, 3), "nir_darkness_2024": round(rel1, 3), "delta_ndvi": round(float(ctx["dndvi"][comp].mean()), 3), "delta_brightness": round(float(dl[comp].mean()), 3)})
    return comps


def _extra(c) -> dict:
    return {"suspect_flags": c.get("suspect_flags", []), "info_flags": c.get("info_flags", []), "osm_major_overlap": c.get("osm_major_overlap"),
            "context": c.get("context", {})}


# ---- export -------------------------------------------------------------------------------------------
EVAL_NOT_MEASURED = {
    "road_segmentation": {"status": "not_measured"},
    "change_detection": {"status": "not_measured"},
    "surface_indicators": {"status": "not_measured"},
}
LIMITS = [
    "Candidates from a heuristic comparison of two model predictions; no accuracy has been measured.",
    "The model was trained on 2024 imagery against OSM weak labels (assumed widths, unverified positions, 2026 snapshot) and is applied unchanged to 2019.",
    "Road widening or narrowing smaller than about tol_px pixels (20 m) cannot be detected at 10 m resolution.",
    "Scores are uncalibrated model-probability differences, not the probability that a change is real.",
    "Centerlines are the longest path through a skeleton; branches are dropped.",
    "Season, shadow, registration and resolution effects are only partly controlled (tolerance, hysteresis, minimum size); every feature needs manual review.",
    "suspect_flags are untuned heuristics (water-level change, cloud/haze/shadow, field/crop edge, non-linear shape, OSM-2026 contradiction). A flag means 'check this first'; no flag does NOT mean confirmed.",
    "The road model is applied to 2019 although it was trained on 2024; the 2024 map contains more predicted road than the 2019 map, so 'new road' candidates are probably inflated by that year bias.",
    "Only motorway/trunk/primary roads were learned (variant B); secondary and tertiary roads were ignored in training, so their changes are not reliably found.",
]
FRONTEND_V1_TYPE = {"new_road": ("new_road", "model_candidate_new"), "modified_widening": ("widened", "model_candidate_widening"),
                    "missing_road": ("lost_road", "model_candidate_missing")}


def to_geo(comps, labels, transform, crs, px_m, year_from, year_to, prm: Params, extra_meta: dict | None = None):
    """Build (polygons_fc, lines_v1_fc, report) as GeoJSON-ready dicts in EPSG:4326."""
    import geopandas as gpd
    from rasterio import features
    from shapely.geometry import LineString, shape

    by_id = {c["id"]: c for c in comps}
    polys, pprops = [], []
    for geom, val in features.shapes(labels, mask=labels > 0, transform=transform):
        c = by_id.get(int(val))
        if c is None:
            continue
        polys.append(shape(geom))
        pprops.append({"id": f"CAND-{c['id']:04d}", "type": c["type"], "area_m2": round(c["area_px"] * px_m * px_m), "score_uncalibrated": round(c["score"], 3),
                       "year_from": year_from, "year_to": year_to, "qa_flags": c["qa_flags"], "needs_review": True, "status": "unvalidated_candidate", "sample": False,
                       **_extra(c)})
    gp = gpd.GeoDataFrame(pprops, geometry=polys, crs=crs).to_crs("EPSG:4326") if polys else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")

    lines, lprops = [], []
    # list order = file order in the app: candidates without suspect flags first, then by model score
    for c in sorted(comps, key=lambda c: (len(c.get("suspect_flags", [])), -c["score"])):
        if c["type"] not in FRONTEND_V1_TYPE or len(c["path"]) < 2:
            continue
        xy = [transform @ (cc + 0.5, rr + 0.5) for rr, cc in c["path"]]
        ln = LineString(xy)
        length_m = path_length_px(c["path"]) * px_m
        ftype, sub = FRONTEND_V1_TYPE[c["type"]]
        lines.append(ln)
        lprops.append({"id": f"CAND-{c['id']:04d}", "type": ftype, "subtype": sub, "name": "Model candidate (unvalidated)",
                       "length_km": round(length_m / 1000, 2), "width_m": round(c["area_px"] * px_m * px_m / max(length_m, 1.0), 1),
                       "area_m2": round(c["area_px"] * px_m * px_m), "confidence": round(max(0.0, min(1.0, c["score"])), 2),
                       "year_from": year_from, "year_to": year_to, "sample": False, "needs_review": True, "qa_flags": c["qa_flags"], **_extra(c)})
    gl = gpd.GeoDataFrame(lprops, geometry=lines, crs=crs).to_crs("EPSG:4326") if lines else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")

    counts = {t: sum(1 for c in comps if c["type"] == t) for t in ("new_road", "missing_road", "modified_widening", "modified_narrowing")}
    dropped_v1 = counts["modified_narrowing"]
    meta = {"sample": False, "status": "model_output_unvalidated", "generator": "TERRAVEX ml/scripts/13_change_detection.py",
            "years": [year_from, year_to], "params": prm.__dict__, "evaluation": EVAL_NOT_MEASURED, "limits": LIMITS, **(extra_meta or {})}
    poly_fc = {"type": "FeatureCollection", "metadata": meta, "features": [_feat(r) for r in gp.__geo_interface__["features"]]}
    line_fc = {"type": "FeatureCollection",
               "metadata": {**meta, "model": None,
                            "frontend_note": "Frontend contract v1: LineString only; types mapped new->new_road, widening/extension->widened, missing->lost_road. "
                                             f"{dropped_v1} 'modified_narrowing' candidate(s) have no v1 type and are only in the polygon file. "
                                             "`model` is null on purpose: no metric exists. StatCards.tsx needs a null guard before this file can be loaded."},
               "features": [_feat(r) for r in gl.__geo_interface__["features"]]}
    report = {"counts": counts, "km_approx": {t: round(sum(path_length_px(c["path"]) for c in comps if c["type"] == t) * px_m / 1000, 1) for t in counts},
              "frontend_v1_lines": len(lprops), "evaluation": EVAL_NOT_MEASURED, "limits": LIMITS, "params": prm.__dict__}
    return poly_fc, line_fc, report


def _feat(f):  # drop geopandas' bbox/id noise
    return {"type": "Feature", "properties": f["properties"], "geometry": f["geometry"]}
