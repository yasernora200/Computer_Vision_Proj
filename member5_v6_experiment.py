"""Member 5: offline classical multi-feature experiment (V6 candidate).
Run from project root. No changes to project files or the dataset.
Normal-only fit/calibration, then developmental comparison on V5's test set.
This evaluates binary inspection, not improved defect localization.
"""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import csv
import json
import sys
import numpy as np
import cv2

CATEGORIES = {'good':22,'bent':25,'color':22,'flip':23,'scratch':23}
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


def metrics(rows):
    tp = sum(r['truth']=='defect' and r['prediction']=='defect' for r in rows)
    tn = sum(r['truth']=='good' and r['prediction']=='good' for r in rows)
    fp = sum(r['truth']=='good' and r['prediction']=='defect' for r in rows)
    fn = sum(r['truth']=='defect' and r['prediction']=='good' for r in rows)
    ug = sum(r['truth']=='good' and r['prediction']=='unscored' for r in rows)
    ud = sum(r['truth']=='defect' and r['prediction']=='unscored' for r in rows)
    def div(a,b): return a/b if b else None
    return dict(total=len(rows),coverage=div(tp+tn+fp+fn,len(rows)),TP=tp,TN=tn,FP=fp,FN=fn,
                unscored_good=ug,unscored_defect=ud,accuracy=div(tp+tn,len(rows)),
                precision=div(tp,tp+fp),recall=div(tp,tp+fn+ud),f1=div(2*tp,2*tp+fp+fn+ud))


def write_csv(path, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    root=Path.cwd()
    if not (root/'pipeline.py').is_file():
        raise RuntimeError('Run from E:/Computer_Vision_Proj')
    sys.path.insert(0,str(root))
    from pipeline import align_for_inspection, parse_params
    from cv_modules.filters import gaussian_blur,canny_edges
    from cv_modules.morphology import clean_mask,find_defects,defect_area_ratio
    data=root/'data'/'metal_nut'
    train=sorted((data/'train_good').glob('*.png'))
    tests={cat:sorted((data/'test'/cat).glob('*.png')) for cat in CATEGORIES}
    if len(train)!=220 or any(len(tests[c])!=n for c,n in CATEGORIES.items()):
        raise RuntimeError('Expected 220 normal training and 115 test images')
    p=parse_params()
    def read(path):
        im=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if im is None or im.shape!=(512,512,3): raise ValueError('Invalid BGR image '+str(path))
        return im
    def mask(g):
        return clean_mask(canny_edges(gaussian_blur(g,size=p['kernel'],sigma=p['sigma']),low=p['low'],high=p['high']),close_size=p['close_size'],open_size=p['open_size'])
    ref=cv2.cvtColor(read(data/'reference.png'),cv2.COLOR_BGR2GRAY)
    rm=mask(ref)
    # Erode the exterior and exclude dark central hole via reference intensity.
    # This is just a feature support, not a modification of Member 2's mask.
    inner=cv2.erode(rm,np.ones((15,15),np.uint8))>0
    inner &= cv2.GaussianBlur(ref,(0,0),2)>40
    if inner.sum()<10000: raise RuntimeError('Reference support too small')
    def inspect(path):
        start=perf_counter(); im=read(path); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); m=mask(g)
        a,am=align_for_inspection(g,m,ref,rm)
        if a['homography'] is None or am is None: raise ValueError(a.get('failure') or 'alignment failed')
        H=np.asarray(a['homography'],float)
        bgr=cv2.warpPerspective(im,H,(SIDE,SIDE),flags=cv2.INTER_LINEAR)
        defects=find_defects(a['aligned'],am,ref,rm)
        area=100*defect_area_ratio(defects,am)
        support=inner & (cv2.erode(am,np.ones((15,15),np.uint8))>0)
        record={'base':(area,1-float(a['mask_iou']),1-float(a['ncc'])), 'patch':patch_features(bgr,support)}
        record['feature_ms']=round((perf_counter()-start)*1000,2)
        return record
    # Fixed seeded split, all model decisions before reading test images.
    perm=np.random.default_rng(512).permutation(len(train)); fit=[train[i] for i in perm[:120]]; cal=[train[i] for i in perm[120:]]
    out=root.parent/('SmartPart_V6_Experiment_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(); print('Output:',out,flush=True)
    def collect(paths, label):
        records=[]; errors=[]
        for i,path in enumerate(paths,1):
            try: records.append((path,inspect(path)))
            except Exception as e: errors.append({'filename':path.name,'split':label,'error':str(e)})
            if i%10==0 or i==len(paths): print(f'{label}: {i}/{len(paths)}, valid={len(records)}',flush=True)
        return records,errors
    fit_records, errors=collect(fit,'Fit'); cal_records, err=collect(cal,'Calibration'); errors+=err
    if len(fit_records)<108 or len(cal_records)<90: raise RuntimeError('Too few valid normal samples; no test evaluation')
    model=fit_patches([r for _,r in fit_records]); fit_matrix=[]
    for path,r in fit_records:
        try: fit_matrix.append(scores(r,model))
        except ValueError as e: errors.append({'filename':path.name,'split':'Fit scores','error':str(e)})
    if len(fit_matrix)<108: raise RuntimeError('Too few valid normal fit scores')
    center,scale=fit_fusion(np.stack(fit_matrix)); cal_rows=[]
    for path,r in cal_records:
        try:
            v=scores(r,model); s,reason=fuse(v,center,scale)
            cal_rows.append(dict(filename=path.name,score=s,dominant_feature=reason,**dict(zip(NAMES,map(float,v)))))
        except ValueError as e: errors.append({'filename':path.name,'split':'Calibration scores','error':str(e)})
    if len(cal_rows)<90: raise RuntimeError('Too few valid normal calibration scores')
    threshold=float(np.percentile([r['score'] for r in cal_rows],95))
    write_csv(out/'calibration.csv',cal_rows)
    np.savez_compressed(out/'normal_model.npz',patch_valid=model[0],patch_center=model[1],patch_scale=model[2],feature_center=center,feature_scale=scale,threshold=threshold)
    print(f'Fixed V6 score threshold: {threshold:.6f}',flush=True)
    rows=[]; index=0
    for cat,paths in tests.items():
        for path in paths:
            index+=1; row=dict(category=cat,filename=path.name,truth='good' if cat=='good' else 'defect',prediction='unscored')
            try:
                r=inspect(path); v=scores(r,model); s,reason=fuse(v,center,scale)
                row.update(score=s,prediction='defect' if s>threshold else 'good',dominant_feature=reason,feature_ms=r['feature_ms'],**dict(zip(NAMES,map(float,v))))
            except Exception as e: row['error']=str(e)
            rows.append(row)
            print(f'Test {index}/115 {cat}/{path.name}: {row["prediction"]} score={row.get("score", "")}',flush=True)
    write_csv(out/'test_results.csv',rows)
    if errors: write_csv(out/'normal_errors.csv',errors)
    report=dict(protocol='V6 exploratory comparison; same test set previously inspected in V5; no independent test claim',fit_selected=120,fit_valid=len(fit_matrix),calibration_selected=100,calibration_valid=len(cal_rows),threshold=threshold,normal_calibration_flagged=sum(r['score']>threshold for r in cal_rows),feature_names=NAMES,overall=metrics(rows),per_category={c:metrics([r for r in rows if r['category']==c]) for c in CATEGORIES},localization='Not evaluated; V5 defect maps are unchanged',timing='feature_ms excludes feature lab figures, mesh and UI; not comparable to V5 end-to-end time')
    payload=json.dumps(report,indent=2,allow_nan=False)
    (out/'summary.json').write_text(payload,encoding='utf-8')
    print(payload); print('Saved:',out)

if __name__=='__main__': main()
