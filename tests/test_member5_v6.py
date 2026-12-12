import numpy as np
import pytest
import cv2
import member5_v6 as v6


def test_model_load_and_score(tmp_path):
    p=tmp_path/'normal_model.npz'
    ok=np.ones(256,dtype=bool)
    np.savez_compressed(p,patch_valid=ok,patch_center=np.zeros((256,7)),patch_scale=np.ones((256,7)),feature_center=np.zeros(5),feature_scale=np.ones(5),threshold=4.3)
    model,center,scale,threshold=v6.load_model(p)
    record={'base':(0.,0.,0.),'patch':np.zeros((256,7))}
    assert v6.fuse(v6.scores(record,model),center,scale)[0]==0
    record['patch'][:3,:2]=5
    score,dominant=v6.fuse(v6.scores(record,model),center,scale)
    assert score>threshold and dominant=='lab_color'


def test_invalid_model(tmp_path):
    p=tmp_path/'bad.npz'
    np.savez_compressed(p,patch_valid=np.ones(256,dtype=bool),patch_center=np.zeros((256,7)),patch_scale=np.zeros((256,7)),feature_center=np.zeros(5),feature_scale=np.ones(5),threshold=4.3)
    with pytest.raises(ValueError):v6.load_model(p)


def test_missing_model_and_nondefault_settings(monkeypatch):
    monkeypatch.delenv('SMARTPART_V6_MODEL',raising=False)
    assert v6.evaluate({})['status']=='unavailable'
    assert v6.evaluate({'parameters':{'kernel':3}},'dummy.npz')['status']=='unavailable'
    assert v6.evaluate({'parameters':v6.DEFAULTS,'defect_area':None},'dummy.npz')['status']=='unavailable'


def test_patch_feature_support():
    im=np.full((512,512,3),128,np.uint8)
    support=np.zeros((512,512),bool);support[:32,:32]=True
    patch=v6.patch_features(im,support)
    assert patch.shape==(256,7) and np.isfinite(patch[0]).all()
    assert np.isnan(patch[1:]).all()
