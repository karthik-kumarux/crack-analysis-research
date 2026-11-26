import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from crack_research.bootstrap import cluster_bootstrap

class BootstrapTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(Series=s,Image=i,Gridline=g,Stage=t,MANwidth=100.,M3_width=100.+(60 if t%2 else 0),R3_Ordinary=float(t%2)) for s in 'ABCD' for i in range(2) for g in range(i+1) for t in range(1,7)])
    def test_units_and_determinism(self):
        for unit in ('location','image'):
            out,names,draws,weights,overall=cluster_bootstrap(self.fixture(),unit,12,progress=lambda _:None)
            self.assertEqual(len(out),15); self.assertEqual(draws.shape,(4,12,3)); self.assertEqual(overall.shape,(12,3))
            np.testing.assert_allclose(draws[:,:,0],30.)
            np.testing.assert_allclose(draws[:,:,1],50.)
            np.testing.assert_allclose(draws[:,:,2],1.)
            np.testing.assert_array_equal(draws,cluster_bootstrap(self.fixture(),unit,12,progress=lambda _:None)[2])
    def test_incomplete_stage_rejected(self):
        with self.assertRaises(ValueError): cluster_bootstrap(self.fixture().iloc[1:],'image',2)
    def test_single_class_auc(self):
        d=self.fixture(); d['M3_width']=100.
        out,_,_,_,_=cluster_bootstrap(d,'location',4,progress=lambda _:None)
        auc=out[out.Metric.str.endswith('AUROC')]
        self.assertTrue(auc.Estimate.isna().all()); self.assertTrue((auc.Valid_Replicates==0).all())
