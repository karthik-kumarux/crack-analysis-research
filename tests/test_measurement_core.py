"""Synthetic smoke tests, not a replay of published results."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from crack_research.features import (estimate_width, perturbation_analysis,
    canonical_width_inputs, generate_perturbations)
from crack_research.models import create_width_model, create_reliability_model
from crack_research.calibration import calibrate_threshold
from crack_research.resolution import degrade_profiles, DEGRADATION_FACTORS, SAMPLING_PHASES
from crack_research.metrics import evaluate_resolution_predictions

class MeasurementCoreTests(unittest.TestCase):
    def test_analytical(self):
        flat = np.full(501, 180.0)
        self.assertEqual(estimate_width(flat), (0.0, 0.0, False))
        p = flat.copy(); p[245:256] = 0
        w, _, edge = estimate_width(p, sigma=0)
        self.assertEqual(w, 11 * 3.96875)
        self.assertFalse(edge)
        self.assertEqual(len(perturbation_analysis(p)), 7)

    def test_features_and_perturbations(self):
        x = np.full((3, 501), 180.0); x[1, 240:260] = 20
        a = canonical_width_inputs(x)
        b = canonical_width_inputs(np.asfortranarray(x))
        self.assertEqual(a.shape, (3, 107))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(len(list(generate_perturbations(x))), 6)
        with self.assertRaises(ValueError): canonical_width_inputs(x[:, :500])

    def test_model_configuration(self):
        a = create_width_model().get_params()
        b = create_reliability_model().get_params()
        self.assertEqual((a['loss'], a['max_iter'], a['max_bins'], a['random_state']),
                         ('absolute_error', 120, 64, 42))
        self.assertEqual((b['max_iter'], b['max_leaf_nodes'], b['random_state']), (100, 15, 42))
        self.assertFalse(a['early_stopping']); self.assertFalse(b['early_stopping'])

    def test_calibration_ties_and_abstention(self):
        # Two tied observations must be accepted or rejected together.
        self.assertEqual(calibrate_threshold([0.1, 0.1, 0.2, 0.3, 0.4], [0, 60, 0, 0, 0]), -1.0)
        self.assertEqual(calibrate_threshold([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0, 0, 0, 60]), 0.4)
        self.assertEqual(calibrate_threshold([0.1, 0.2], [51, 80]), -1.0)

    def test_degradation_all_21_configurations(self):
        x = np.vstack([np.full(501, 150.0), np.full(501, 200.0)])
        x[1,250] = 0
        count = 0
        for factor in DEGRADATION_FACTORS:
            for phase in ([0.0] if factor == 1 else SAMPLING_PHASES):
                with self.subTest(factor=factor, phase=phase):
                    y = degrade_profiles(x, factor, phase)
                    self.assertEqual(y.shape, x.shape)
                    self.assertTrue(y.flags.f_contiguous)
                    self.assertEqual(y.dtype, np.float64)
                    np.testing.assert_allclose(y[0], 150, atol=1e-9, rtol=0)
                    self.assertTrue(np.isfinite(y).all())
                    self.assertGreaterEqual(y.min(), -1e-9)
                    self.assertLessEqual(y.max(), 200+1e-9)
                    if factor == 1: np.testing.assert_array_equal(x,y)
                    else: self.assertGreater(y[1].min(), 0)
                count += 1
        self.assertEqual(count, 21)

    def test_metrics(self):
        result = evaluate_resolution_predictions(np.array([0., 0., 0., 0.]),
            np.array([0., 60., 0., 80.]), np.array([.1,.9,.2,.8]), np.array([1,1,2,2]))
        self.assertEqual(result['MAE_um'], 35)
        self.assertEqual(result['Failure_Rate_pct'], 50)
        self.assertEqual(result['Macro_AUROC'], 1)
        self.assertEqual(result['Macro_AP'], 1)
        self.assertEqual(result['Valid_AUC_Folds'], 2)

if __name__ == '__main__': unittest.main(verbosity=2)
