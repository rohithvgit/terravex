"""Logic tests for terravex.change using SYNTHETIC fixtures.

These check that the comparison rules behave as documented. They say NOTHING about how well a
trained model + this heuristic will find real changes (no real data, no model involved).
Run:  python -m unittest tests.test_change_logic -v   (from the ml/ folder)
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terravex.change import Params, detect_changes, to_geo  # noqa: E402

H = W = 220


def blank():
    return np.zeros((H, W), np.float32)


def hline(p, row, c0, c1, width, v=0.9):
    r0 = row - width // 2
    p[r0:r0 + width, c0:c1] = v


def vline(p, col, r0, r1, width, v=0.9):
    c0 = col - width // 2
    p[r0:r1, c0:c0 + width] = v


class ChangeLogic(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones((H, W), bool)
        self.prm = Params(thr=0.5, p_absent=0.2, tol_px=2, min_px=12)

    def run_case(self, old, new, valid=None):
        return detect_changes(old, new, self.valid if valid is None else valid, self.prm)

    def types(self, comps):
        return sorted(c["type"] for c in comps)

    def test_unchanged_road_gives_nothing(self):
        old, new = blank(), blank()
        for p in (old, new):
            hline(p, 50, 10, 200, 3)
        _, comps = self.run_case(old, new)
        self.assertEqual(comps, [])

    def test_one_pixel_registration_shift_is_not_a_change(self):
        old, new = blank(), blank()
        hline(old, 70, 10, 200, 3)
        hline(new, 71, 10, 200, 3)  # shifted by 1 px (< tol_px)
        _, comps = self.run_case(old, new)
        self.assertEqual(comps, [], "a 1 px shift must be absorbed by the tolerance")

    def test_new_isolated_road(self):
        old, new = blank(), blank()
        vline(new, 150, 20, 120, 3)
        _, comps = self.run_case(old, new)
        self.assertEqual(self.types(comps), ["new_road"])

    def test_missing_isolated_road(self):
        old, new = blank(), blank()
        hline(old, 150, 30, 170, 3)
        _, comps = self.run_case(old, new)
        self.assertEqual(self.types(comps), ["missing_road"])

    def test_widening_is_modified_not_new(self):
        old, new = blank(), blank()
        hline(old, 100, 10, 200, 3)
        hline(new, 100, 10, 200, 11)  # 3 px -> 11 px: well beyond tolerance
        _, comps = self.run_case(old, new)
        self.assertTrue(comps, "a large widening should be found")
        self.assertTrue(all(c["type"] == "modified_widening" for c in comps), self.types(comps))

    def test_new_spur_connected_to_existing_road_is_new_not_modified(self):
        """Nearly every real new road joins the network; that must not turn it into a 'modification'."""
        old, new = blank(), blank()
        for p in (old, new):
            hline(p, 60, 10, 210, 3)               # existing road in both epochs
        vline(new, 120, 62, 190, 3)                # new road leaving it at one end only
        _, comps = self.run_case(old, new)
        self.assertEqual(self.types(comps), ["new_road"], self.types(comps))
        self.assertIn("connected_to_existing_road", comps[0]["qa_flags"])

    def test_missing_spur_connected_to_existing_road_is_missing_not_modified(self):
        old, new = blank(), blank()
        for p in (old, new):
            hline(p, 60, 10, 210, 3)
        vline(old, 120, 62, 190, 3)                # branch that existed in 2019 only
        _, comps = self.run_case(old, new)
        self.assertEqual(self.types(comps), ["missing_road"], self.types(comps))
        self.assertIn("connected_to_existing_road", comps[0]["qa_flags"])

    def test_lengthening_a_road_is_new_road(self):
        old, new = blank(), blank()
        hline(old, 100, 10, 100, 3)
        hline(new, 100, 10, 200, 3)                # same road, 100 px longer
        _, comps = self.run_case(old, new)
        self.assertEqual(self.types(comps), ["new_road"], self.types(comps))

    def test_small_widening_below_tolerance_is_not_detected(self):
        old, new = blank(), blank()
        hline(old, 100, 10, 200, 3)
        hline(new, 100, 10, 200, 5)  # +1 px each side: inside tol_px
        _, comps = self.run_case(old, new)
        self.assertEqual(comps, [], "documented limit: widening <= tol_px is invisible")

    def test_tiny_blob_is_discarded(self):
        old, new = blank(), blank()
        new[180:183, 20:23] = 0.95  # 9 px < min_px
        _, comps = self.run_case(old, new)
        self.assertEqual(comps, [])

    def test_low_confidence_difference_is_not_a_change(self):
        old, new = blank(), blank()
        vline(new, 100, 20, 120, 3, v=0.4)  # never reaches thr
        _, comps = self.run_case(old, new)
        self.assertEqual(comps, [])

    def test_hysteresis_other_epoch_must_be_clearly_absent(self):
        old, new = blank(), blank()
        vline(new, 60, 20, 120, 3, v=0.9)
        vline(old, 60, 20, 120, 3, v=0.35)  # old below thr but above p_absent -> ambiguous, not "new"
        _, comps = self.run_case(old, new)
        self.assertEqual(comps, [], "an ambiguous earlier epoch must not produce a 'new road'")

    def test_invalid_support_is_dropped(self):
        old, new = blank(), blank()
        vline(new, 150, 20, 120, 3)
        valid = self.valid.copy()
        valid[:, 140:160] = False  # no clear observations there
        _, comps = self.run_case(old, new, valid)
        self.assertEqual(comps, [])

    def test_mixed_scene_counts(self):
        old, new = blank(), blank()
        for p in (old, new):
            hline(p, 50, 10, 200, 3)           # unchanged
        hline(old, 70, 10, 200, 3); hline(new, 71, 10, 200, 3)   # jitter
        vline(new, 150, 90, 200, 3)            # new
        hline(old, 150, 20, 100, 3)            # missing
        _, comps = self.run_case(old, new)
        self.assertEqual(self.types(comps), ["missing_road", "new_road"])

    def test_geojson_export_is_valid_and_labelled_unvalidated(self):
        old, new = blank(), blank()
        vline(new, 150, 20, 120, 3)
        hline(old, 180, 30, 170, 3)
        labels, comps = self.run_case(old, new)
        tf = from_origin(750000, 1460000, 10, 10)
        poly, line, rep = to_geo(comps, labels, tf, "EPSG:32643", 10.0, 2019, 2024, self.prm)
        json.dumps(poly); json.dumps(line)  # serialisable
        self.assertEqual(len(poly["features"]), 2)
        self.assertEqual(line["metadata"]["model"], None)           # no fabricated metric
        self.assertTrue(all(v["status"] == "not_measured" for v in poly["metadata"]["evaluation"].values()))
        for f in poly["features"] + line["features"]:
            self.assertTrue(f["properties"]["needs_review"])
            self.assertFalse(f["properties"]["sample"])
            lon, lat = (f["geometry"]["coordinates"][0][0] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"][0])[:2]
            self.assertTrue(70 < lon < 80 and 8 < lat < 20, (lon, lat))   # EPSG:4326 near southern India
        self.assertEqual({f["properties"]["type"] for f in line["features"]}, {"new_road", "lost_road"})
        self.assertGreater(rep["km_approx"]["new_road"], 0.5)        # ~100 px x 10 m


if __name__ == "__main__":
    unittest.main()
