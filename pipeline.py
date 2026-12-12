"""Member 5 orchestration only. Team algorithm modules are not modified."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import math
import cv2
import numpy as np
from cv_modules.filters import gaussian_blur, canny_edges, auto_thresholds
from cv_modules.morphology import clean_mask, find_defects, skeleton, defect_area_ratio
from cv_modules.features_shape import process as process_features
from cv_modules.align_stub import align_by_rotation

ROOT = Path(__file__).resolve().parent
REFERENCE_PATH = ROOT / 'data' / 'metal_nut' / 'reference.png'


def parse_params(raw=None):
    raw = raw or {}
    def number(key, default, lo, hi, integer=False):
        value = raw.get(key, default)
        if value is None or value == '':
            return None
        try:
            n = float(value)
        except (ValueError, TypeError):
            raise ValueError(f'Invalid {key}') from None
        if not math.isfinite(n) or not lo <= n <= hi or (integer and not n.is_integer()):
            raise ValueError(f'Invalid {key}: expected {lo}–{hi}')
        return int(n) if integer else n
    p = dict(kernel=number('kernel', 5, 1, 31, True), sigma=number('sigma', 1.0, .1, 5),
             low=number('low', None, 0, 2048), high=number('high', None, 0, 2048),
             close_size=number('close_size', 7, 1, 31, True), open_size=number('open_size', 5, 1, 31, True),
             threshold=number('threshold', None, 0, 100))
    for k in ('kernel','close_size','open_size'):
        if p[k] is None or p[k] % 2 != 1: raise ValueError(f'{k} must be a positive odd integer')
    if p['sigma'] is None: raise ValueError('sigma required')
    if (p['low'] is None) != (p['high'] is None): raise ValueError('Provide both Canny thresholds or neither')
    if p['low'] is not None and p['high'] <= p['low']: raise ValueError('Canny high must exceed low')
    return p



# Fixed sanity floor, not a classification threshold. Low overlap means that
# reference-based scoring is unreliable, not that a part is necessarily good/bad.
MIN_ALIGNMENT_IOU = 0.50


def align_for_inspection(gray, mask, reference, ref_mask):
    """Use the team's existing rigid registration, not feature homography.

    Store a homogeneous 3x3 query-to-reference transform for compatibility
    with all V4 consumers (inverse mapping, mask and 2.5D display).
    """
    result = dict(aligned=gray, homography=None, method='Rotation + translation',
                  transform_type='rigid_affine', n_inliers=None, inlier_ratio=None,
                  mask_iou=None, ncc=None, failure=None)
    def reject(reason):
        result['failure'] = reason
        return result, None
    if not np.any(mask) or not np.any(ref_mask):
        return reject('Empty input or reference mask')
    try:
        aligned, aligned_mask, matrix, ncc = align_by_rotation(gray, mask, reference, ref_mask)
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            return reject('Invalid affine transform')
        linear = matrix[:, :2]
        if not (np.allclose(linear.T @ linear, np.eye(2), atol=1e-5) and
                np.isclose(np.linalg.det(linear), 1.0, atol=1e-5)):
            return reject('Non-rigid transform')
        if aligned.shape != reference.shape or aligned_mask.shape != ref_mask.shape:
            return reject('Invalid aligned dimensions')
        if not np.any(aligned_mask) or not np.isfinite(ncc) or not -1.000001 <= ncc <= 1.000001:
            return reject('Empty aligned mask or undefined correlation')
        a, b = aligned_mask > 0, ref_mask > 0
        overlap = float(np.count_nonzero(a & b) / np.count_nonzero(a | b))
        result.update(mask_iou=overlap, ncc=float(ncc))
        if overlap < MIN_ALIGNMENT_IOU:
            return reject('Mask overlap below registration sanity floor')
        H = np.vstack((matrix, [0., 0., 1.]))
        result.update(aligned=aligned, homography=H.tolist())
        return result, aligned_mask
    except (ValueError, TypeError, cv2.error, FloatingPointError, np.linalg.LinAlgError) as exc:
        return reject(f'Rotation alignment failed: {exc}')


def run(image, params=None):
    p = parse_params(params)
    if not isinstance(image, np.ndarray) or image.size == 0 or image.dtype != np.uint8:
        raise ValueError('Expected a non-empty uint8 image')
    original = cv2.resize(image, (512,512))
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original.copy()
    reference = cv2.imread(str(REFERENCE_PATH), cv2.IMREAD_GRAYSCALE)
    if reference is None: raise FileNotFoundError('Reference image not found')
    reference = cv2.resize(reference,(512,512))
    timings = {}; t = perf_counter()
    blurred = gaussian_blur(gray, size=p['kernel'], sigma=p['sigma'])
    low, high = auto_thresholds(blurred) if p['low'] is None else (p['low'],p['high'])
    edges = canny_edges(blurred, low=low, high=high)
    timings['Filtering'] = (perf_counter()-t)*1000; t=perf_counter()
    mask = clean_mask(edges, close_size=p['close_size'], open_size=p['open_size'])
    skel = skeleton(mask)
    # Use the same selected parameters on both images for comparison.
    rb = gaussian_blur(reference, size=p['kernel'], sigma=p['sigma'])
    ref_mask = clean_mask(canny_edges(rb, low=p['low'], high=p['high']), close_size=p['close_size'], open_size=p['open_size'])
    timings['Morphology']=(perf_counter()-t)*1000; t=perf_counter()
    # Member 3 already supports saving its own authentic diagnostic figures.
    with TemporaryDirectory(prefix='smartpart_') as directory:
        features = process_features(reference, gray, out_dir=directory)
        figures = {key: cv2.imread(str(Path(directory)/name), cv2.IMREAD_COLOR) for key,name in features.get('figures',{}).items()}
    alignment, aligned_mask = align_for_inspection(gray, mask, reference, ref_mask)
    timings['Feature matching & alignment']=(perf_counter()-t)*1000; t=perf_counter()
    aligned = alignment['aligned']; defects = overlay = diff = None; defect_area = None
    regions=[]; warnings=[]
    H = alignment['homography']; valid = H is not None and aligned_mask is not None
    if valid:
        H = np.asarray(H, dtype=np.float64)
        if np.any(aligned_mask):
            defects=find_defects(aligned, aligned_mask, reference, ref_mask)
            defect_area=defect_area_ratio(defects,aligned_mask)
            diff=cv2.absdiff(aligned,reference)
            # The display overlay uses the reference coordinate frame, just like the defect map.
            overlay=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
            painted=overlay.copy(); painted[defects>0]=(65,55,255)
            overlay=cv2.addWeighted(overlay,.40,painted,.60,0)
            n,_,stats,_=cv2.connectedComponentsWithStats((defects>0).astype(np.uint8), connectivity=8)
            for x,y,w,h,a in sorted(stats[1:],key=lambda v:int(v[4]),reverse=True):
                regions.append(dict(x=int(x),y=int(y),w=int(w),h=int(h),area_px=int(a)))
            for i,r in enumerate(regions[:50],1):
                x,y,w,h=(r[k] for k in ('x','y','w','h'))
                cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(65,55,255),1)
                cv2.putText(overlay,str(i),(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,(65,55,255),1,cv2.LINE_AA)
    if defect_area is None:
        verdict='match_failed'; warnings.append('Alignment or mask unavailable; reference-based defect scoring was not performed. ' + (alignment['failure'] or ''))
    elif p['threshold'] is None:
        verdict='pending'; warnings.append('Decision threshold not calibrated. No pass/fail claim.')
    else:
        verdict='defect' if defect_area*100 > p['threshold'] else 'good'
        warnings.append('Experimental threshold supplied by user; not a validated quality decision.')
    timings['Defect analysis']=(perf_counter()-t)*1000
    t=perf_counter(); mesh=None; mesh_status='Member 4 module unavailable'; mesh_frame=None
    try:
        from member5_mesh import build
    except ImportError:
        warnings.append('Member 4 module is unavailable. Pull the latest team main.')
    else:
        # The defect map belongs to the aligned frame; never mix it with the raw image.
        mesh_frame='reference-aligned' if defects is not None else 'query (no defect depth adjustment)'
        mesh=build(aligned if defects is not None else gray, defects)
        # Display-only mask; keep all original vertices, faces, normals and export.
        display_mask = mask.copy()
        hole = features.get('hough', {}).get('hole_circles', [])
        hole_used = False
        if hole:
            x, y, r = map(int, hole[0])
            if 0 <= x < 512 and 0 <= y < 512 and 0 < r < 256 and display_mask[y, x]:
                cv2.circle(display_mask, (x, y), r, 0, -1)
                hole_used = True
        if defects is not None:
            display_mask = cv2.warpPerspective(display_mask, H, (512,512), flags=cv2.INTER_NEAREST)
        from member5_mesh import attach_display_mask
        attach_display_mask(mesh, display_mask, hole_used)
        mesh_status='Member 4 intensity-derived 2.5D height map'
        timings['2.5D mesh']=(perf_counter()-t)*1000
    return dict(stages=dict(original=original,reference=reference,gray=gray,blurred=blurred,edges=edges,mask=mask,skeleton=skel,aligned=aligned if valid else None,defect_map=defects,difference=diff,overlay=overlay,**figures),
                features=features,alignment=alignment,defect_area=defect_area,verdict=verdict,mesh=mesh,
                mesh_status=mesh_status,mesh_frame=mesh_frame,regions=regions,timings={k:round(v,2) for k,v in timings.items()},
                parameters={**p,'effective_low':round(float(low),2),'effective_high':round(float(high),2)},warnings=warnings,
                decision_mode='experimental' if p['threshold'] is not None else 'uncalibrated')
