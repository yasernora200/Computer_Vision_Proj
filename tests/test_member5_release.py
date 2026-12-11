import sys
import types
import numpy as np
import cv2
import member5_v6 as v6


def test_v6_recomputes_bgr_reference_and_uses_returned_mask(monkeypatch):
    bgr=np.full((512,512,3),[30,140,220],np.uint8)
    ref=np.full((512,512,3),[90,160,100],np.uint8)
    expected=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
    full=np.full((512,512),255,np.uint8)
    seen={}
    filters=types.ModuleType('cv_modules.filters')
    filters.gaussian_blur=lambda g,**kw:g
    filters.canny_edges=lambda g,**kw:g
    morph=types.ModuleType('cv_modules.morphology')
    morph.clean_mask=lambda g,**kw:full.copy()
    morph.find_defects=lambda *a:np.zeros_like(full)
    morph.defect_area_ratio=lambda *a:0.0
    pipe=types.ModuleType('pipeline')
    def align(g,m,r,rm):
        seen['reference']=r.copy()
        return dict(homography=np.eye(3).tolist(),aligned=g,mask_iou=1.,ncc=1.),full.copy()
    pipe.align_for_inspection=align
    for n,m in [('cv_modules.filters',filters),('cv_modules.morphology',morph),('pipeline',pipe)]:
        monkeypatch.setitem(sys.modules,n,m)
    r=v6.extract_record(bgr,ref)
    assert np.array_equal(seen['reference'],expected)
    assert r['base']==(0.,0.,0.)
    assert r['patch'].shape==(256,7)


def test_portable_launcher_default_path():
    import run_member5
    assert run_member5.DEFAULT_MODEL == run_member5.ROOT/'models'/'member5'/'normal_model.npz'
