import unittest
from unittest.mock import patch

import numpy as np

from geometry import solve_vp, validate_geometry
from var_offside import classify, robust_fit, run, sample_margins

SHAPE = (800, 1400)
PLAYERS = np.array([[850, 560], [865, 570], [1150, 590]])


def line(name, a, b, check=False, factor=1):
    f = robust_fit(np.linspace(a, b, 120) * factor)
    return dict(f, name=name, check_only=check, role="holdout" if check else "fit")


class GeometryTests(unittest.TestCase):
    def test_cross_family_zero_residual_is_not_verification(self):
        middle = line("midfield", (600, 420), (600, 760))
        wrong = line("white lengthwise", (670, 370), (1100, 370))
        real = line("penalty front", (790, 420), (1100, 730), check=True)
        vp, residual = solve_vp([middle, wrong])
        np.testing.assert_allclose(vp, [600, 370])
        np.testing.assert_allclose(residual, 0, atol=1e-10)
        self.assertEqual(validate_geometry([middle, wrong], PLAYERS, SHAPE).status, "unverified")
        v = validate_geometry([middle, wrong, real], PLAYERS, SHAPE)
        self.assertEqual(v.status, "failed")
        self.assertGreater(max(v.checks[0][1:]), 10)

    def test_independent_markings_verify_at_multiple_resolutions(self):
        for factor in (0.5, 1, 2):
            fs = [line("midfield", (600, 450), (600, 750), factor=factor),
                  line("penalty front", (800, 430), (1100, 730), factor=factor),
                  line("goal area", (760, 310), (1200, 530), check=True, factor=factor)]
            v = validate_geometry(fs, PLAYERS * factor, np.array(SHAPE) * factor)
            self.assertEqual(v.status, "verified")
            np.testing.assert_allclose(v.vp, np.array([600, 230]) * factor)
            self.assertEqual(len(v.solve_set), 2)

    def test_repeated_fragment_does_not_count_as_holdout(self):
        fs = [line("one", (600, 400), (600, 530)),
              line("two", (800, 430), (1100, 730)),
              line("fragment of one", (600, 600), (600, 750), check=True)]
        self.assertEqual(validate_geometry(fs, PLAYERS, SHAPE).status, "unverified")
        self.assertEqual(fs[2]["role"], "duplicate")

    def test_degenerate_and_curved(self):
        a = line("one", (600, 400), (600, 750))
        b = line("parallel", (700, 400), (700, 750))
        self.assertIsNone(solve_vp([a, b])[0])
        self.assertEqual(validate_geometry([a, b], PLAYERS, SHAPE).status, "failed")
        a["bend"] = 8
        self.assertIn("curved", validate_geometry([a, b], PLAYERS, SHAPE).reason)

    def test_all_samples_invalid_never_produces_a_call(self):
        fs = [line("one", (600, 400), (600, 750)),
              line("two", (800, 430), (1100, 730))]
        with patch("var_offside.solve_vp", return_value=(None, None)):
            margins = sample_margins(fs, np.array([600, 230]), *PLAYERS, SHAPE, 20, 2.5, 7)
        self.assertEqual(classify("verified", margins), ("no_samples", None))
        self.assertEqual(classify("failed", np.ones(10)), ("failed", None))
        self.assertEqual(classify("verified", np.array([-1, 1])), ("close", 0.5))

    def test_pipeline_does_not_fall_back_to_raw_margin(self):
        fs = [line("one", (600, 400), (600, 750)),
              line("two", (800, 430), (1100, 730)),
              line("three", (760, 310), (1200, 530), check=True)]
        cfg = dict(image="fake", parallel_lines=[dict(name=f["name"]) for f in fs],
                   defender=dict(candidates=[dict(pt=PLAYERS[0])]),
                   attacker=dict(candidates=[dict(pt=PLAYERS[1])]), goal_ref=PLAYERS[2])
        with patch("var_offside.cv2.imread", return_value=np.zeros((*SHAPE, 3), np.uint8)), \
                patch("var_offside.build_features"), patch("var_offside.fit_reference", side_effect=fs):
            result = run(cfg, 0, None)
        self.assertEqual(result["geometry"], "verified")
        self.assertEqual(result["verdict"], "no_samples")
        self.assertIsNone(result["p_offside"])


if __name__ == "__main__":
    unittest.main()
