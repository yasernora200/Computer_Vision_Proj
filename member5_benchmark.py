"""Offline Member 5 benchmark. No team code or dataset files are modified."""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

COUNTS = {'good': 22, 'bent': 25, 'color': 22, 'flip': 23, 'scratch': 23}
FIELDS = ['category', 'filename', 'truth', 'score_percent', 'prediction',
          'alignment_method', 'alignment_mask_iou', 'alignment_ncc', 'inliers', 'iou', 'pipeline_ms', 'error']


def inspect(path, run):
    row = dict.fromkeys(FIELDS, '')
    row['filename'] = path.name
    start = perf_counter()
    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (512, 512, 3):
            raise ValueError('Expected readable 512x512 BGR image')
        result = run(image)
        row['pipeline_ms'] = round((perf_counter()-start)*1000, 2)
        alignment = result['alignment']
        row['alignment_method'] = alignment.get('method', '')
        for key, field in [('mask_iou','alignment_mask_iou'), ('ncc','alignment_ncc'), ('n_inliers','inliers')]:
            if alignment.get(key) is not None:
                row[field] = alignment[key]
        score = result['defect_area']
        if score is None or not np.isfinite(score) or not 0 <= score <= 1:
            row['error'] = 'No valid defect score (alignment or mask unavailable): ' + (alignment.get('failure') or '')
            return row, None, None
        row['score_percent'] = float(score)*100
        return row, result['stages']['defect_map'], result['alignment']['homography']
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
        return row, None, None


def query_iou(pred, H, gt_path):
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt is None or gt.shape != (512, 512):
        raise ValueError('Missing or incorrectly sized ground truth: ' + str(gt_path))
    # Pipeline's defect map is in reference coordinates. Map it back to query.
    H = np.asarray(H, dtype=np.float64)
    inverse = np.linalg.inv(H)
    back = cv2.warpPerspective((pred > 0).astype(np.uint8), inverse, (512, 512),
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    a, b = back > 0, gt > 0
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b)/union) if union else 1.0


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def div(n, d):
    return n/d if d else None


def summarize(rows):
    valid = [r for r in rows if r['prediction'] in ('good', 'defect')]
    tp = sum(r['truth']=='defect' and r['prediction']=='defect' for r in valid)
    tn = sum(r['truth']=='good' and r['prediction']=='good' for r in valid)
    fp = sum(r['truth']=='good' and r['prediction']=='defect' for r in valid)
    fn = sum(r['truth']=='defect' and r['prediction']=='good' for r in valid)
    missed_defect = sum(r['truth']=='defect' for r in rows if r['prediction']=='unscored')
    ious = [r['iou'] for r in rows if r['iou'] != '']
    times = [r['pipeline_ms'] for r in rows if r['pipeline_ms'] != '']
    return dict(total=len(rows), scored=len(valid), unscored=len(rows)-len(valid),
                coverage=div(len(valid),len(rows)), TP=tp,TN=tn,FP=fp,FN=fn,
                unscored_defects=missed_defect,
                strict_accuracy=div(tp+tn,len(rows)), scored_accuracy=div(tp+tn,len(valid)),
                precision_scored=div(tp,tp+fp), recall_all_defects=div(tp,tp+fn+missed_defect),
                recall_scored=div(tp,tp+fn), f1_scored=div(2*tp,2*tp+fp+fn),
                f1_with_unscored_defects_as_misses=div(2*tp,2*tp+fp+fn+missed_defect),
                iou_count=len(ious), mean_iou_scored_defects=float(np.mean(ious)) if ious else None,
                mean_pipeline_ms=float(np.mean(times)) if times else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--calibration-count', type=int, default=40)
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from pipeline import run
    data = project/'data'/'metal_nut'
    train = sorted((data/'train_good').glob('*.png'))
    assert len(train)==220, 'Expected 220 training images'
    assert 10 <= args.calibration_count <= len(train), 'Calibration count must be 10..220'
    cases = {c: sorted((data/'test'/c).glob('*.png')) for c in COUNTS}
    for c, files in cases.items():
        assert len(files)==COUNTS[c], f'Unexpected count for {c}: {len(files)}'
        if c!='good':
            for p in files:
                assert (data/'gt'/c/(p.stem+'_mask.png')).is_file(), f'Missing mask for {p}'
    out = project.parent / ('SmartPart_Evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    print('Output:', out, flush=True)
    selected = [train[i] for i in np.linspace(0,len(train)-1,args.calibration_count,dtype=int)]
    cal = []
    for i, p in enumerate(selected, 1):
        row, _, _ = inspect(p,run)
        row.update(category='train_good',truth='good')
        cal.append(row)
        print(f'Calibration {i}/{len(selected)} {p.name} score={row["score_percent"]} {row["error"]}',flush=True)
    write_csv(out/'calibration.csv',cal)
    scores = [r['score_percent'] for r in cal if r['score_percent']!='']
    if len(scores)<max(10,int(np.ceil(.8*len(cal)))):
        raise RuntimeError('Too few valid calibration scores. See calibration.csv; no threshold selected.')
    threshold = float(np.percentile(scores,95))
    print(f'Fixed threshold: {threshold:.6f}% (95th percentile of valid training scores)',flush=True)
    rows=[]
    for c, files in cases.items():
        for p in files:
            row, pred, H = inspect(p,run)
            row.update(category=c,truth='good' if c=='good' else 'defect')
            score=row['score_percent']
            row['prediction']='unscored' if score=='' else ('defect' if score>threshold else 'good')
            if c!='good' and pred is not None:
                try:
                    row['iou']=query_iou(pred,H,data/'gt'/c/(p.stem+'_mask.png'))
                except Exception as exc:
                    row['error'] += f' | IoU: {exc}'
            rows.append(row)
            print(f'Test {len(rows)}/115 {c}/{p.name}: {row["prediction"]} score={score} IoU={row["iou"]} {row["error"]}',flush=True)
    write_csv(out/'test_results.csv',rows)
    summary=dict(calibration_selected=len(cal),calibration_valid=len(scores),threshold_percent=threshold,
                 threshold_rule='95th percentile of valid scores on deterministic evenly spaced train_good subset',
                 settings='V5 rigid rotation + translation; pipeline.run(image) defaults; verdict recomputed using same score > threshold rule',
                 overall=summarize(rows),per_category={c:summarize([r for r in rows if r['category']==c]) for c in COUNTS})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    print('Saved:',out,flush=True)


if __name__=='__main__':
    main()
