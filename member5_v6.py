"""Optional Member 5 V6 scoring adapter, based on the offline experiment.
No training, no change to V5 verdict, no change to defect map or geometry.
"""
from pathlib import Path
import os
import numpy as np
import cv2

NAMES = ('gray_defect_area','shape_mismatch','correlation_loss','lab_color','local_texture')
BLOCK = 32
SIDE = 512


def tiles(a):
    return a.reshape(16, BLOCK, 16, BLOCK).transpose(0,2,1,3).reshape(256, BLOCK*BLOCK)


def patch_features(bgr, support):
    """Patch statistics on common, eroded part support, in reference coordinates."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l = lab[:,:,0]
    smooth = cv2.GaussianBlur(l,(0,0),2)
    residual = np.abs(l-smooth)
    gx = cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)/8
    gy = cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)/8
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    top = cv2.morphologyEx(l,cv2.MORPH_TOPHAT,k)
    black = cv2.morphologyEx(l,cv2.MORPH_BLACKHAT,k)
    arrays = [tiles(x) for x in (lab[:,:,1],lab[:,:,2],residual,gx*gx,gy*gy,gx*gy,top,black)]
    masks = tiles(support.astype(bool))
    output = np.full((256,7),np.nan,np.float32)
    for i in np.flatnonzero(masks.sum(axis=1)>=BLOCK*BLOCK*.6):
        keep = masks[i]
        a,b,h,xx,yy,xy,t,bl = (x[i][keep] for x in arrays)
        energy = float(xx.mean()+yy.mean())
        anis = float(np.hypot(xx.mean()-yy.mean(),2*xy.mean())/(energy+1e-6))
        output[i] = [a.mean(),b.mean(),np.percentile(h,95),np.sqrt(energy),anis,np.percentile(t,95),np.percentile(bl,95)]
    return output


def fit_patches(records):
    stack = np.stack([r['patch'] for r in records])
    ok = np.isfinite(stack).all(axis=2).sum(axis=0)>=max(10, int(.75*len(records)))
    if ok.sum()<20:
        raise RuntimeError('Insufficient consistently visible training patches')
    selected = stack[:,ok,:]
    center = np.nanmedian(selected,axis=0)
    mad = np.nanmedian(np.abs(selected-center),axis=0)
    scale = np.maximum(1.4826*mad,np.array([1.,1.,.5,.3,.05,1.,1.]))
    return ok, center, scale


def scores(record, model):
    ok, center, scale = model
    patch = record['patch'][ok]
    visible = np.isfinite(patch).all(axis=1)
    if visible.sum()<max(10,int(.5*ok.sum())):
        raise ValueError('Insufficient common visible patches')
    z = np.abs((patch[visible]-center[visible])/scale[visible])
    # Local chromatic changes and texture anomalies. Use top three patch values
    # to avoid one isolated noisy pixel determining the entire decision.
    color = np.sqrt(np.mean(z[:,:2]**2,axis=1))
    texture = np.max(z[:,2:],axis=1)
    def top3(v):
        return float(np.mean(np.sort(v)[-3:]))
    values = np.array([*record['base'],top3(color),top3(texture)],float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite feature score')
    return values


def fit_fusion(matrix):
    # Robust feature scale learned from fit normals, not test images.
    center = np.median(matrix,axis=0)
    mad = np.median(np.abs(matrix-center),axis=0)
    floors = np.array([.15,.002,.015,.1,.1])
    scale = np.maximum(1.4826*mad,floors)
    return center,scale


def fuse(values, center, scale):
    z = (values-center)/scale
    return float(np.max(z)), NAMES[int(np.argmax(z))]



DEFAULTS = dict(kernel=5, sigma=1., low=None, high=None, close_size=7, open_size=5)

def load_model(path):
    with np.load(path, allow_pickle=False) as f:
        ok = f['patch_valid']
        pc, ps = f['patch_center'], f['patch_scale']
        fc, fs = f['feature_center'], f['feature_scale']
        threshold = float(f['threshold'].item())
    if ok.shape != (256,) or ok.dtype != np.bool_ or int(ok.sum()) < 20:
        raise ValueError('Invalid patch support')
    if pc.shape != (int(ok.sum()),7) or ps.shape != pc.shape or fc.shape != (5,) or fs.shape != (5,):
        raise ValueError('Invalid model dimensions')
    if not all(np.isfinite(a).all() for a in (pc,ps,fc,fs,threshold)) or np.any(ps <= 0) or np.any(fs <= 0):
        raise ValueError('Invalid model values')
    return (ok,pc,ps),fc,fs,threshold


def extract_record(image, reference_bgr):
    """Reproduce the original offline V6 extraction, including PNG BGR decode.

    V5 decodes the reference directly to grayscale; that can round differently.
    Do not change V5 registration, maps or mesh just to reproduce V6.
    """
    from pipeline import align_for_inspection
    from cv_modules.filters import gaussian_blur, canny_edges
    from cv_modules.morphology import clean_mask, find_defects, defect_area_ratio
    for name, im in (("query", image), ("reference", reference_bgr)):
        if not isinstance(im, np.ndarray) or im.shape != (SIDE, SIDE, 3) or im.dtype != np.uint8:
            raise ValueError(f"Invalid {name} BGR image")
    def mask(g):
        return clean_mask(canny_edges(gaussian_blur(g,size=5,sigma=1.),low=None,high=None),close_size=7,open_size=5)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ref = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    m, rm = mask(gray), mask(ref)
    inner = (cv2.erode(rm,np.ones((15,15),np.uint8))>0) & (cv2.GaussianBlur(ref,(0,0),2)>40)
    if inner.sum()<10000:
        raise ValueError('Reference support too small')
    a, am = align_for_inspection(gray,m,ref,rm)
    if a['homography'] is None or am is None:
        raise ValueError(a.get('failure') or 'V6 alignment failed')
    H = np.asarray(a['homography'],float)
    bgr = cv2.warpPerspective(image,H,(SIDE,SIDE),flags=cv2.INTER_LINEAR)
    defects = find_defects(a['aligned'],am,ref,rm)
    area = 100*defect_area_ratio(defects,am)
    support = inner & (cv2.erode(am,np.ones((15,15),np.uint8))>0)
    return {'base':(area,1-float(a['mask_iou']),1-float(a['ncc'])), 'patch':patch_features(bgr,support)}


def evaluate(result, model_path=None):
    """Score using the original V6 preprocessing, independent of V5 display."""
    from time import perf_counter
    started = perf_counter()
    def unavailable(reason):
        return dict(status='unavailable', reason=reason)
    path = model_path or os.environ.get('SMARTPART_V6_MODEL')
    if not path:
        return unavailable('Launch run_member5.py with the calibrated normal_model.npz.')
    if any(result.get('parameters',{}).get(k) != v for k,v in DEFAULTS.items()):
        return unavailable('V6 model requires default Gaussian, automatic Canny and morphology settings.')
    try:
        model,center,scale,threshold=load_model(path)
        from pipeline import REFERENCE_PATH
        reference_bgr=cv2.imread(str(REFERENCE_PATH),cv2.IMREAD_COLOR)
        record=extract_record(result['stages']['original'],reference_bgr)
        values=scores(record,model); score,reason=fuse(values,center,scale)
        standardized=(values-center)/scale
        return dict(status='scored', prediction='defect' if score>threshold else 'good', score=score, threshold=threshold, dominant_feature=reason, features=dict(zip(NAMES,map(float,values))), standardized=dict(zip(NAMES,map(float,standardized))), feature_ms=round((perf_counter()-started)*1000,2))
    except (OSError,ValueError,KeyError,TypeError,cv2.error) as e:
        return unavailable(str(e))
