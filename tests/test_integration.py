import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from crack_research.integration import global_nms, segment_patch, screen_geometry, select_rois, sample_selected_rois, predict_profiles

class IntegrationTests(unittest.TestCase):
    def test_global_nms(self):
        boxes=pd.DataFrame([(1,'crack',.9,0.,0.,100.,100.),(2,'crack',.8,1.,1.,101.,101.),(3,'crack',.7,200.,0.,300.,100.)],columns=['Tile_ID','Class','Confidence','X1','Y1','X2','Y2'])
        out=global_nms(boxes);self.assertEqual(out.Tile_ID.tolist(),[1,3]);self.assertEqual(out.Detection_ID.tolist(),[1,2])
    def test_segmentation_geometry_and_spacing(self):
        rgb=np.full((521,800,3),200,np.uint8);rgb[256:265,80:720]=15
        region,components,summary=segment_patch(rgb,0,0,[0,0,800,521],1)
        self.assertGreater(len(components),0);self.assertGreater(summary['Skeleton_Pixels'],0)
        geometry=screen_geometry({1:region},pd.DataFrame({'Detection_ID':[1],'Confidence':[.8]}),0,521,800)
        selected=select_rois(geometry);self.assertGreater(len(selected),0)
        centres=selected[['Center_X','Center_Y']].to_numpy();dist=np.linalg.norm(centres[:,None]-centres[None,:],axis=2);self.assertTrue((dist[np.triu_indices(len(centres),1)]>=100).all())
        profiles=sample_selected_rois(rgb,0,selected);self.assertEqual(profiles.shape,(len(selected),501));self.assertTrue(np.isfinite(profiles).all())
    def test_profile_inference(self):
        class W:
            def predict(self,x):assert x.shape==(1,107);return np.array([12.])
        class R:
            def predict_proba(self,x):assert x.shape==(1,108) and x[0,0]==12;return np.array([[.9,.1]])
        w,r=predict_profiles(np.full((2,501),100.),W(),R());np.testing.assert_array_equal(w,[12,12]);np.testing.assert_array_equal(r,[.1,.1])
