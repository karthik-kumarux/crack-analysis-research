"""Small synthetic checks of fold orchestration; no research data used."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from crack_research import nested

class WidthStub:
    def fit(self, X, y):
        self.groups = set(X[:, 0]); return self
    def predict(self, X):
        assert not self.groups & set(X[:, 0])
        return np.full(len(X), 25.)

class RiskStub:
    def fit(self, X, y):
        self.groups = set(X[:, 1]); assert X.shape[1] == 108
        assert set(y) == {0, 1}; return self
    def predict_proba(self, X):
        assert not self.groups & set(X[:, 1])
        return np.tile([.75, .25], (len(X), 1))

class NestedTests(unittest.TestCase):
    def test_nested_fold_isolation(self):
        series = np.repeat(['A','B','C','D'], 8)
        X = np.zeros((32,107)); X[:,0] = np.repeat(np.arange(4),8)
        ref = np.tile([25.,100.],16)
        with patch.object(nested,'create_width_model',side_effect=WidthStub) as w, patch.object(nested,'create_reliability_model',side_effect=RiskStub) as r:
            widths, risks, folds, inner = nested.run_nested(X,ref,series,progress=lambda _:None)
        self.assertEqual(w.call_count,16); self.assertEqual(r.call_count,4)
        self.assertEqual(len(inner),96)
        np.testing.assert_array_equal(folds,np.repeat(np.arange(1,5),8))
        np.testing.assert_array_equal(widths,np.full(32,25.))
        np.testing.assert_array_equal(risks,np.full(32,.25))
        for fold in range(1,5):
            records = [row for row in inner if row[0]==fold]
            self.assertEqual([row[1] for row in records],np.flatnonzero(folds!=fold).tolist())
    def test_invalid_groups(self):
        with self.assertRaises(ValueError):
            nested.run_nested(np.zeros((3,107)),np.zeros(3),np.array(['a','b','c']))
