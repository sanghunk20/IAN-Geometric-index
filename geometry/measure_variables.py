"""Measure the five geometric variables and the index from a third molar mask and a mandibular canal mask.

In this code the final mandibular canal mask is called `lumen`.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import SimpleITK as sitk
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent/'geometry_engine'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'index'))
import qc_reviewed_validation as Q
from score_index import load_parameters,score
from containment_check import guarded_classification

def measure_arrays(image, raw_tooth, lumen, output_dir):
    """image carries the physical geometry; arrays are (z, y, x) on exactly its grid.
    raw_tooth is the third molar mask BEFORE the canal voxels are subtracted.
    lumen is the final binary mandibular canal mask (after boundary refinement and review).
    """
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=False)
    np.testing.assert_allclose(np.asarray(image.GetDirection()).reshape(3,3),np.eye(3),atol=1e-6,rtol=0)
    for mask in [raw_tooth,lumen]:
        if mask.shape!=tuple(image.GetSize()[::-1]) or not np.isin(mask,[0,1]).all() or not mask.any():
            raise ValueError('Nonempty binary masks on the image grid required')
    raw_tooth=Q.C.largest_cc(np.asarray(raw_tooth,bool));lumen=np.asarray(lumen,bool)
    coords=np.argwhere(raw_tooth|lumen);lo=np.maximum(coords.min(0)-4,0);hi=np.minimum(coords.max(0)+5,raw_tooth.shape)
    sl=tuple(slice(a,b) for a,b in zip(lo,hi));lumen=lumen[sl];tooth=raw_tooth[sl]
    cropped=sitk.RegionOfInterest(image,[int(v) for v in (hi-lo)[::-1]],[int(v) for v in lo[::-1]])
    labels=lumen.astype(np.uint8);labels[tooth]=2
    evidence={}
    classify=guarded_classification(Q.V.classify,evidence)
    with patch.object(Q.V,'classify',classify):
        result,final_tooth=Q.measure(cropped,labels,lumen,folder)
    result['containment_adjudication']=evidence or {'full_mesh_fallback_used':False}
    flags=set(result['flags'])-{'compression_search_window_incomplete'}
    result['qc_pass']=bool(result['all_five_finite'] and not flags)
    if result['qc_pass']:
        params=load_parameters();s=score([result[m['column']] for m in params['measurements']],params)
        result.update(index=float(s['index']),z=float(s['z']),positive=bool(s['positive']))
    with (folder/'result.json').open('x') as f:json.dump(Q.clean(result),f,indent=2,allow_nan=False)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tooth',required=True,help='third molar mask (NIfTI/NRRD), before subtracting the canal')
    ap.add_argument('--lumen',required=True,help='final mandibular canal mask on the same voxel grid')
    ap.add_argument('--output',required=True,help='new output folder (must not exist)')
    ap.add_argument('--tooth-label',type=int,default=1);ap.add_argument('--lumen-label',type=int,default=1)
    a=ap.parse_args();sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    tooth=sitk.DICOMOrient(sitk.ReadImage(a.tooth),'LPS');lumen=sitk.DICOMOrient(sitk.ReadImage(a.lumen),'LPS')
    if tooth.GetSize()!=lumen.GetSize():raise ValueError('Input masks must share a physical voxel grid')
    for field in ['GetOrigin','GetSpacing','GetDirection']:
        np.testing.assert_allclose(getattr(tooth,field)(),getattr(lumen,field)(),atol=1e-6,rtol=0)
    result=measure_arrays(tooth,sitk.GetArrayFromImage(tooth)==a.tooth_label,sitk.GetArrayFromImage(lumen)==a.lumen_label,a.output)
    print(json.dumps(Q.clean(result),indent=2,allow_nan=False))

if __name__=='__main__':main()
