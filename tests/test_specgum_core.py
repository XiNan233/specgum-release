"""Unit tests for core SpecGUM and exact left-continuous split-group IE-CRC primitives."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from specgum import (
    calibrate_crc_exact_left_continuous,
    compute_specgum,
    weighted_median_rows,
)


class TestSpecGUMCore(unittest.TestCase):
    def test_lemma1_pythagorean_identity_and_shift_invariance(self):
        rng = np.random.default_rng(42)
        N, V = 128, 4
        y_full = rng.normal(0.0, 2.0, size=N)
        view_preds = rng.normal(0.0, 2.0, size=(N, V))
        y_shape = y_full + rng.normal(0.0, 0.3, size=N)
        y_mag = y_full + rng.normal(0.0, 0.5, size=N)
        u_stat = rng.uniform(0.1, 1.0, size=N)
        w_v = np.array([0.40, 0.30, 0.20, 0.10])

        out = compute_specgum(y_full, view_preds, y_shape, y_mag, w_v, u_stat)

        # Exact Pythagorean identity: u_band^2 == V_w + Delta_coup^2
        np.testing.assert_allclose(
            out["u_band"] ** 2,
            out["u_vw"] ** 2 + out["u_coup"] ** 2,
            rtol=1e-12,
            atol=1e-12,
        )

        # Exact quadrature relations
        np.testing.assert_allclose(
            out["u_phys"] ** 2,
            0.5 * out["u_band"] ** 2 + 0.5 * out["u_rep"] ** 2,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            out["u_specgum"] ** 2,
            out["u_phys"] ** 2 + u_stat ** 2,
            rtol=1e-12,
            atol=1e-12,
        )

        # Property 3: uniform additive shift invariance
        c = 17.35
        out_shift = compute_specgum(
            y_full + c, view_preds + c, y_shape + c, y_mag + c, w_v, u_stat
        )
        np.testing.assert_allclose(out["u_vw"], out_shift["u_vw"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out["u_coup"], out_shift["u_coup"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out["u_specgum"], out_shift["u_specgum"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(out["y_med_w"] + c, out_shift["y_med_w"], rtol=1e-10, atol=1e-10)

    def test_weighted_median_midpoint_and_outlier_immunity(self):
        # Exact midpoint tie: sum_{j<=k*} w_(j) == 0.5 -> average of adjacent values
        vals = np.array([[10.0, 20.0, 30.0, 40.0]])
        w_tie = np.array([0.25, 0.25, 0.25, 0.25])
        np.testing.assert_allclose(weighted_median_rows(vals, w_tie), [25.0], atol=1e-12)

        # Single-band extreme outlier immunity when max(w_v) < 0.5
        vals_corrupt = np.array([[10.0, 10.5, 11.0, 1e6]])
        w_safe = np.array([0.30, 0.30, 0.20, 0.20])
        self.assertLess(weighted_median_rows(vals_corrupt, w_safe)[0], 12.0)

    def test_theorem1_exact_left_continuous_iecrc(self):
        # Non-strict jump counterexample (with |g| >= 5 qualifying group screen):
        # M = 1 group of 5 samples all at score s = 0 with oot = 1, alpha = 0.60.
        # Under strict inequality '<', (L(0) + 1) / (1 + 1) = 0.5 <= 0.60, so
        # lambda_hat = 0.0 and strict delivery I[0 < 0] = 0 yields L(0) = 0 <= 0.60.
        s = np.zeros(5, dtype=np.float64)
        oot = np.ones(5, dtype=np.float64)
        g = np.array(["G1"] * 5)
        th = calibrate_crc_exact_left_continuous(s, oot, g, alphas=(0.49, 0.60))

        self.assertEqual(th["M_cal_groups"], 1)
        self.assertFalse(th["feasible_ie"]["0.49"])
        self.assertEqual(th["ie"]["0.49"], float("-inf"))
        self.assertTrue(th["feasible_ie"]["0.60"])
        self.assertEqual(th["ie"]["0.60"], 0.0)
        delivered = s < th["ie"]["0.60"]
        self.assertEqual(float(np.mean(delivered * oot)), 0.0)

        # Zero-loss regime with M = 4 qualifying groups and alpha = 0.25 -> attains +inf
        s_four = np.repeat([0.1, 0.2, 0.3, 0.4], 5)
        oot_zero = np.zeros(20, dtype=np.float64)
        g_four = np.repeat(["G1", "G2", "G3", "G4"], 5)
        th_pos = calibrate_crc_exact_left_continuous(s_four, oot_zero, g_four, alphas=(0.20, 0.25))
        self.assertTrue(th_pos["feasible_ie"]["0.20"])
        self.assertEqual(th_pos["ie"]["0.20"], float("inf"))
        self.assertEqual(th_pos["ie"]["0.25"], float("inf"))

    def test_published_results_integrity(self):
        audit_path = REPO_ROOT / "results" / "independent_audit.json"
        res_path = REPO_ROOT / "results" / "confirmation_results.json"
        man_path = REPO_ROOT / "results" / "pre_unblind_manifest.json"

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        res = json.loads(res_path.read_text(encoding="utf-8"))
        man = json.loads(man_path.read_text(encoding="utf-8"))

        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(audit["total_independent_checks"], 1888)
        self.assertLessEqual(audit["max_rounding_diff"], 1e-4)
        self.assertEqual(len(res["tasks"]), 10)
        self.assertEqual(man["sealed_predictions_sha256"], res["verified_sealed_sha256"])


if __name__ == "__main__":
    unittest.main()
