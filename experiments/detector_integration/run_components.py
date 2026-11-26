"""Replay archived detector integration components; no fresh detector inference."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from crack_research.integration import global_nms, segment_patch, screen_geometry, select_rois, predict_profiles
HASHES = {'10_Detector_Integration/region_01.npz': '3b3e8b210d0eac69c7adf2fa3bd40bf493b943081fb3b73d736adef26f896712', '10_Detector_Integration/region_02.npz': 'c37c6854f436c9e207549a07501c45be912d9cd6fd079bae162cfbb2e3a14c0a', '10_Detector_Integration/region_03.npz': '726c22c358ce324e79986e1b16e46d7b1251e717152690471eba88f6e4da77ec', '10_Detector_Integration/region_04.npz': '54b2cc73bc5659b0c1bdb8dce4dc7a0a369c0cf5be7eaf9b066b92ab43c63bfd', '10_Detector_Integration/region_05.npz': '98218a17a81baf86110fe0a634764a3d905fddbd644d0eefec4f1a4fabefb7a2', '10_Detector_Integration/region_06.npz': '110fcff40f3e5cd98449c599e720a6a0f239492cf3d0405d338a943ca839ade9', '10_Detector_Integration/region_07.npz': 'd988c6cff7d0d924330a542ba4905c3d5802950581e0c0acc08ba9db3a18c0be', '10_Detector_Integration/region_08.npz': '4294b1dd95a54869ba713ad162b83c7075e0f41db9bd89b49d651ed683c8124e', '10_Detector_Integration/region_09.npz': '35f9baaac456f8580be1156a4ddb4bdb087396921b497b89b62cdd17b5dec07b', '10_Detector_Integration/region_10.npz': '67837be0995788558aa43b27cd778fc5f8078150d45cfc0273116775b2d2e5a0', '10_Detector_Integration/region_11.npz': 'dd3765c4077352b3aaaea60b7f5e80264e0c63b09defcd969659ab58ce0f8b7b', '10_Detector_Integration/region_12.npz': 'cde07ba5e71a16538b20a29d2cf27c86ad572719943ec8dff5de502121399718', '10_Detector_Integration/tiled_raw_detections.csv': '678435908bba96c4ae4503bbdde1f6ffc615a7c61940b39ec7261fbf4080d8e0', '10_Detector_Integration/global_nms_detections.csv': 'e95dd436da6c3b6b3d4be745383594d936c78cff5f3dbb52b042d2039b782834', '10_Detector_Integration/detector_components.csv': '491ca7a45e0286605909395056f47bde671643c4092608fa6f746d4e4fb1d509', '10_Detector_Integration/detector_segmentation_summary.csv': '35dcd308426d7fffc4ccf264daed1718c22418d070c577977b4681de33110df6', '10_Detector_Integration/integrated_geometry_candidates.csv': '8cba6ddac45c4a3585d57559d177494d2be0e975b31ea278580eac3d3dddb6da', '10_Detector_Integration/integrated_geometry_summary.csv': '5161ae07e6a364cd0c58bf521f405873a4cbaf473f1edeeb20bacf26b5093016', '10_Detector_Integration/integrated_measurement_results.csv': '6d0ce358af51715bc8793e237f1de0b4cbe5c75f1cb95463510c7ee3d7f3fe81', '10_Detector_Integration/integrated_brightness_profiles.npy': 'be14684f99bee8dc5acc189f02893b5f2979270db8fde9989a52be2d3c1c2cb0', '10_Detector_Integration/integrated_prototype_audit.json': '5eac1aca2dd727434d912c196531273e97dbc4343e91d8aff62e00532da07f42', '08_Source_Images/Fold1_Inference_Models/M3_width_fold1.joblib': 'fe2e48dd1bbcee5d0e3a851a2748ef852acae2295c7e1719b930146279933e70', '08_Source_Images/Fold1_Inference_Models/R3_reliability_fold1.joblib': '3b37311d4247216d7c82445ad1137e003dc753de3553dcee50a3ca806aba83e4'}

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def compare_table(actual, expected, atol=1e-6, rtol=1e-10):
    if list(actual.columns)!=list(expected.columns) or actual.shape!=expected.shape: raise AssertionError(f'Table schema/shape mismatch: {actual.shape} vs {expected.shape}')
    for c in actual.columns:
        if pd.api.types.is_bool_dtype(actual[c]) or not pd.api.types.is_numeric_dtype(actual[c]):
            np.testing.assert_array_equal(actual[c].fillna('None').to_numpy(),expected[c].fillna('None').to_numpy(),err_msg=c)
        else:
            np.testing.assert_allclose(actual[c],expected[c],atol=atol,rtol=rtol,equal_nan=True,err_msg=c)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    root=a.root.resolve();out=a.output_dir.resolve();repo=Path(__file__).resolve().parents[2]
    if out.exists() or not out.is_relative_to(root/'Local_Research_Audit') or out.is_relative_to(repo):raise ValueError('Use a new private audit directory')
    m=root/'Crack_Measurement_Research';d=m/'10_Detector_Integration'
    for path,h in HASHES.items():
        if digest(m/path)!=h:raise ValueError('Hash mismatch: '+path)
    print('Verified',len(HASHES),'preserved assets.')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status='INCOMPLETE',fresh_yolo_inference=False,full_strip_resampling=False,physical_accuracy_validated=False,models_refitted=False,checks={})
    def read(n):return pd.read_csv(d/n,float_precision='round_trip')
    def check(name,func):
        try:func();report['checks'][name]={'passed':True};print('[PASSED]',name,flush=True)
        except (AssertionError,ValueError) as e:report['checks'][name]={'passed':False,'detail':str(e)[:4000]};print('[MISMATCH]',name,str(e)[:400],flush=True)
    try:
        raw=read('tiled_raw_detections.csv');saved=read('global_nms_detections.csv')
        nms=global_nms(raw)
        check('global_nms',lambda:compare_table(nms,saved,atol=1e-9,rtol=0))
        # Replay each stored RGB crop; also preserve historical skeleton input for independent geometry check.
        historical={};generated={};component_rows=[];segment_rows=[]
        for _,det in saved.iterrows():
            k=int(det.Detection_ID)
            with np.load(d/f'region_{k:02d}.npz',allow_pickle=False) as z:
                rgb=z['rgb'];left=int(z['left']);top=int(z['top']);box=z['detection_box'].astype(int).tolist()
                old=dict(RGB=rgb,Labels=z['labels'],Skeleton_Labels=z['skeleton_labels'],Eligible_Labels=z['eligible_labels'].tolist(),Left=left,Top=top,Detection_Box=box)
            historical[k]=old
            new,rows,summary=segment_patch(rgb,left,top,box,k);generated[k]=new;component_rows.extend(rows)
            segment_rows.append(dict(Detection_ID=k,Confidence=det.Confidence,Patch_Width=rgb.shape[1],Patch_Height=rgb.shape[0],**summary))
            def arrays():
                for key in ['Labels','Skeleton_Labels','Eligible_Labels']:np.testing.assert_array_equal(new[key],old[key],err_msg=key)
            check(f'patch_{k:02d}_segmentation',arrays)
        check('component_table',lambda:compare_table(pd.DataFrame(component_rows),read('detector_components.csv')))
        check('segmentation_summary',lambda:compare_table(pd.DataFrame(segment_rows),read('detector_segmentation_summary.csv')))
        # Use original skeletons to isolate geometry from segmentation/library differences.
        geometry=screen_geometry(historical,saved,349,521,9448);expected_geo=read('integrated_geometry_candidates.csv')
        check('geometry_candidates',lambda:compare_table(geometry,expected_geo))
        summary=geometry.groupby('Detection_ID').agg(Candidates=('Geometry_Passed','size'),Passed=('Geometry_Passed','sum')).reset_index();summary['Rejected']=summary.Candidates-summary.Passed;summary['Pass_Rate_pct']=summary.Passed/summary.Candidates*100
        check('geometry_summary',lambda:compare_table(summary,read('integrated_geometry_summary.csv')))
        expected=read('integrated_measurement_results.csv');rois=select_rois(geometry);archived_rois=select_rois(expected_geo)
        columns=['Detection_ID','Component_ID','Center_X','Center_Y','X1','Y1','X2','Y2']
        check('roi_selection_from_replayed_geometry',lambda:compare_table(rois[columns].reset_index(drop=True),expected[columns]))
        check('roi_selection_from_archived_geometry',lambda:compare_table(archived_rois[columns].reset_index(drop=True),expected[columns]))
        profiles=np.load(d/'integrated_brightness_profiles.npy',allow_pickle=False)
        if profiles.shape!=(10,501) or len(expected)!=10:raise ValueError('Unexpected preserved profile count')
        w=joblib.load(m/'08_Source_Images/Fold1_Inference_Models/M3_width_fold1.joblib');r=joblib.load(m/'08_Source_Images/Fold1_Inference_Models/R3_reliability_fold1.joblib')
        if w.n_features_in_!=107 or r.n_features_in_!=108 or list(r.classes_)!=[0,1]:raise ValueError('Model schema mismatch')
        widths,risks=predict_profiles(profiles,w,r)
        check('saved_profile_widths',lambda:np.testing.assert_allclose(widths,expected.Predicted_Width_um,atol=1e-6,rtol=0))
        check('saved_profile_risk_scores',lambda:np.testing.assert_allclose(risks,expected.R3_Risk_Score,atol=1e-7,rtol=0))
        report.update(regions=len(saved),candidates=len(geometry),geometry_passed=int(geometry.Geometry_Passed.sum()),selected_rois=len(rois),profiles_replayed=len(profiles),max_width_difference=float(np.max(np.abs(widths-expected.Predicted_Width_um))),max_risk_difference=float(np.max(np.abs(risks-expected.R3_Risk_Score))))
        report['status']='PASSED' if all(x['passed'] for x in report['checks'].values()) else 'DIAGNOSTIC_MISMATCH'
        geometry.to_csv(out/'geometry_replay.csv',index=False);rois.to_csv(out/'roi_replay.csv',index=False)
    except Exception as e:
        report['error']=f'{type(e).__name__}: {e}';raise
    finally:
        (out/'integration_component_replay.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps(report,indent=2,allow_nan=False));print('FINAL STATUS:',report['status'])
    if report['status']!='PASSED':raise SystemExit(1)

if __name__=='__main__':main()
