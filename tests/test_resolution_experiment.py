import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from crack_research.resolution_experiment import iter_resolution,summarize

class ResolutionExperimentTests(unittest.TestCase):
    def fixture(self):
        return np.full((8,501),150.),np.tile([0.,100.],4),np.repeat([1,2,3,4],2),np.repeat(list('ABCD'),2)
    def test_all_configurations_and_aggregation(self):
        calls=[]
        def predict(p):
            self.assertTrue(p.flags.f_contiguous);calls.append(p.shape)
            return np.zeros(8),np.tile([0.,1.],4)
        out=list(iter_resolution(*self.fixture(),predict))
        self.assertEqual(len(out),21);self.assertEqual(sum(len(x[1]) for x in out),84);self.assertEqual(len(calls),21)
        s=summarize(pd.DataFrame([x[0] for x in out]));np.testing.assert_array_equal(s.Configurations,[1,4,4,4,4,4]);np.testing.assert_allclose(s.MAE_Mean,50);np.testing.assert_allclose(s.AUROC_Mean,1)
    def test_invalid_groups(self):
        p,y,g,s=self.fixture();g[:]=1
        with self.assertRaises(ValueError): list(iter_resolution(p,y,g,s,lambda _:None))
