import unittest

import cv2
import numpy as np

from auto_lines import choose_family, detect_specs, families, midfield_candidates
from geometry import segment
from var_offside import build_features, fit_reference, robust_fit


def project(p, offset=0):
    x, y = p
    den = 1 + 0.007 * x + 0.009 * y
    return np.array([(150 + 10 * x + 3 * y) / den + offset,
                     (250 + 0.8 * x + 8 * y) / den])


def pitch(offset=0):
    # Three transverse lines, two nested boxes opening towards the goal,
    # and two collinear pieces around a midfield occlusion.
    markings = [
        ("midfield", (36, 0), (36, 24)),
        ("midfield-fragment", (36, 29), (36, 65)),
        ("penalty-front", (68, 6), (68, 58)),
        ("goal-area-front", (84, 18), (84, 46)),
        ("outer-a", (68, 6), (100, 6)),
        ("outer-b", (68, 58), (100, 58)),
        ("inner-a", (84, 18), (100, 18)),
        ("inner-b", (84, 46), (100, 46)),
    ]
    return [(name, project(a, offset), project(b, offset)) for name, a, b in markings]


class AutoLinesTests(unittest.TestCase):
    def test_box_topology_picks_transverse_not_longitudinal_family(self):
        fits = [dict(robust_fit(np.linspace(a, b, 75)), name=name, feature="yellow")
                for name, a, b in pitch() if name != "midfield-fragment"]
        groups = families(fits, (850, 1400))
        self.assertEqual(choose_family(fits, groups, (850, 1400)), (0, 1, 2))
        self.assertIn((3, 4, 5, 6), groups)

    def test_one_click_selects_family_without_box_sides(self):
        fits = [dict(robust_fit(np.linspace(a, b, 75)), name=name, feature="yellow")
                for name, a, b in pitch() if name in ("midfield", "penalty-front", "goal-area-front")]
        groups = families(fits, (850, 1400))
        self.assertIsNone(choose_family(fits, groups, (850, 1400)))
        self.assertEqual(choose_family(fits, groups, (850, 1400), project((36, 10))), (0, 1, 2))
        self.assertIsNone(choose_family(fits, groups, (850, 1400), [0, 0]))

    def test_cross_paint_consensus_does_not_extend_confirmed_family(self):
        faces = [entry for entry in pitch()
                 if entry[0] in ("midfield", "penalty-front", "goal-area-front")]
        fits = [dict(robust_fit(np.linspace(a, b, 75)), name=name,
                     feature="yellow" if name == "midfield" else "white")
                for name, a, b in faces]
        self.assertEqual(families(fits, (850, 1400)), [])

    def test_center_circle_identifies_midfield_not_color_alone(self):
        img = np.full((850, 1400, 3), (46, 119, 56), np.uint8)
        color = (0, 220, 245)
        cv2.ellipse(img, (700, 420), (120, 70), 0, 0, 360, color, 5, cv2.LINE_AA)
        fits = []
        for x in (700, 900):
            a, b = (x, 240), (x, 650)
            cv2.line(img, a, b, color, 5, cv2.LINE_AA)
            fits.append(dict(robust_fit(np.linspace(a, b, 75)), feature="yellow"))
        self.assertEqual(midfield_candidates(img, fits), {0})

    def test_detects_current_frame_paint_without_reusing_pixel_anchors(self):
        observed = []
        for offset in (0, 180):
            img = np.full((850, 1400, 3), (46, 119, 56), np.uint8)
            for name, a, b in pitch(offset):
                cv2.line(img, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
                         (0, 220, 245), 5, cv2.LINE_AA)
            # A bright line in the stands is not paint on grass.
            img[:100] = (50, 50, 50)
            cv2.line(img, (20, 35), (1350, 35), (245, 245, 245), 7)
            specs = detect_specs(img, fit_reference, build_features)
            features = build_features(img)
            fits = [f for spec in specs if
                    (f := fit_reference(features, spec, np.hypot(*img.shape[:2]))) is not None]
            self.assertTrue(fits)
            self.assertTrue(all(f["feature"] == "yellow" for f in fits))
            middle = [f for f in fits
                      if abs(project((36, 14), offset) @ f["line"][:2] + f["line"][2]) < 4]
            self.assertEqual(len(middle), 1)
            group = choose_family(fits, families(fits, img.shape), img.shape)
            self.assertIsNotNone(group)
            self.assertTrue(any(fits[i] is middle[0] for i in group))
            observed.append(segment(middle[0]).mean(axis=0)[0])
        self.assertAlmostEqual(observed[1] - observed[0], 180, delta=6)
