"""Member 5 orchestration tests. Stub the feature stage to isolate integration."""
import cv2
import numpy as np
import pytest
import pipeline


def test_parameter_validation():
    assert pipeline.parse_params()['kernel'] == 5
    assert pipeline.parse_params()['low'] is None
    for invalid in ({'kernel':4},{'sigma':'nan'},{'low':30,'high':20},{'low':4},{'threshold':101}):
        with pytest.raises(ValueError):pipeline.parse_params(invalid)


@pytest.fixture
def sample(monkeypatch,tmp_path):
    image=np.zeros((512,512),dtype=np.uint8)
    cv2.circle(image,(256,256),170,170,-1)
    cv2.circle(image,(256,256),60,0,-1)
    path=tmp_path/'reference.png';cv2.imwrite(str(path),image)
    monkeypatch.setattr(pipeline,'REFERENCE_PATH',path)
    def features(ref,gray,out_dir):
        return {'matching':[],'polygon':{},'hough':{},'figures':{}}
    monkeypatch.setattr(pipeline,'process_features',features)
    return image


def test_identity_alignment(monkeypatch,sample):
    monkeypatch.setattr(pipeline,'align_by_rotation',lambda g,m,r,rm:(g.copy(),m.copy(),np.eye(3)[:2],1.0))
    result=pipeline.run(sample)
    assert result['verdict']=='pending'
    assert result['defect_area']==0
    assert result['alignment']['mask_iou']==1
    assert result['alignment']['n_inliers'] is None
    assert result['alignment']['homography']==np.eye(3).tolist()
    assert result['stages']['overlay'].shape==(512,512,3)
    if result['mesh'] is not None:
        assert result['mesh']['vertices'].shape == (65536, 3)
        assert result['mesh']['faces'].shape == (130050, 3)
        assert result['mesh_frame'] == 'reference-aligned'
    assert result['regions']==[]
    assert pipeline.run(sample,{'threshold':1})['verdict']=='good'


def test_failed_alignment(monkeypatch,sample):
    monkeypatch.setattr(pipeline,'align_by_rotation',lambda g,m,r,rm:(g.copy(),m.copy(),np.zeros((2,3)),1.0))
    result=pipeline.run(sample)
    assert result['verdict']=='match_failed'
    assert result['defect_area'] is None
    assert result['stages']['overlay'] is None


def test_rigid_transform_query_to_reference(monkeypatch):
    m=np.zeros((512,512),np.uint8)
    cv2.rectangle(m,(120,100),(250,230),255,-1)
    g=m.copy()
    M=np.array([[1.,0.,35.],[0.,1.,20.]])
    ref=cv2.warpAffine(g,M,(512,512),flags=cv2.INTER_NEAREST)
    monkeypatch.setattr(pipeline,'align_by_rotation',lambda *a:(ref.copy(),ref.copy(),M,1.))
    a,am=pipeline.align_for_inspection(g,m,ref,ref)
    H=np.asarray(a['homography'])
    assert a['mask_iou']==1 and a['ncc']==1
    assert np.array_equal(cv2.warpPerspective(m,H,(512,512),flags=cv2.INTER_NEAREST),am)
    assert np.array_equal(cv2.warpPerspective(am,np.linalg.inv(H),(512,512),flags=cv2.INTER_NEAREST),m)


def test_registration_rejects_empty_or_bad_overlap(monkeypatch):
    g=np.zeros((512,512),np.uint8);g[100:200,100:200]=255
    empty=np.zeros_like(g)
    a,am=pipeline.align_for_inspection(g,empty,g,g)
    assert a['homography'] is None and am is None
    bad=np.zeros_like(g);bad[300:400,300:400]=255
    monkeypatch.setattr(pipeline,'align_by_rotation',lambda *a:(bad,bad,np.eye(3)[:2],0.))
    a,am=pipeline.align_for_inspection(g,g,g,g)
    assert a['homography'] is None and am is None and a['mask_iou']==0
