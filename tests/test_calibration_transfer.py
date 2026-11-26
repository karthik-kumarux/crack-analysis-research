"""Synthetic orchestration tests; no research dataset or model refitting."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from crack_research import calibration_transfer as ct

class WidthStub:
    def fit(self, X, y):
        self.groups = set(X[:,0]); return self
    def predict(self, X):
        assert not self.groups & set(X[:,0])
        return np.full(len(X), 25.)

class RiskStub:
    def fit(self, X, y):
        self.groups = set(X[:,1]); assert len(self.groups)==2
        assert set(y)=={0,1}
        np.testing.assert_array_equal(y, X[:,2])
        return self
    def predict_proba(self, X):
        assert len(set(X[:,1]))==1 and not self.groups & set(X[:,1])
        score = np.where(X[:,2]==1, .9, .1)
        return np.column_stack([1-score,score])

class CalibrationTransferTests(unittest.TestCase):
    def test_rotations_and_isolation(self):
        # Interleaved groups verify inner predictions are restored to train row order.
        series=np.tile(['A','B','C','D'],8)
        X=np.zeros((32,107)); X[:,0]=np.tile(np.arange(4),8)
        X[:,1]=np.repeat([0,1,0,1,0,1,0,1],4)
        refs=np.where(X[:,1]==1,100.,25.)
        with patch.object(ct,'create_width_model',side_effect=WidthStub) as w, patch.object(ct,'create_reliability_model',side_effect=RiskStub) as r:
            result=ct.run_calibration_transfer(X,refs,series,progress=lambda _:None)
        self.assertEqual(w.call_count,36); self.assertEqual(r.call_count,12)
        self.assertEqual(len(result),12)
        self.assertEqual(len(set(zip(result.Test_Series,result.Calibration_Series))),12)
        self.assertTrue((result.Test_Series!=result.Calibration_Series).all())
        np.testing.assert_array_equal(result.Test_Coverage_pct,50.)
        np.testing.assert_array_equal(result.Test_Failure_pct,0.)
        np.testing.assert_array_equal(result.Threshold,.1)
        self.assertEqual(len(ct.summarize_calibration(result)),4)
    def test_abstention(self):
        self.assertEqual(ct.calibrate_threshold([.1,.1,.1,.1],[0,60,0,0]),-1.)
    def test_invalid_groups(self):
        with self.assertRaises(ValueError):
            ct.run_calibration_transfer(np.zeros((3,107)),np.zeros(3),['A','B','C'])
