"""Member 5 local Flask API and interface."""
import sys, base64, time, uuid
from collections import OrderedDict
from threading import Lock
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from pipeline import run, parse_params, REFERENCE_PATH
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=12*1024*1024
DATA=ROOT/'data'/'metal_nut'
JOBS=OrderedDict()
JOB_LOCK=Lock()
MAX_JOBS=4

def remember(mesh):
    key=uuid.uuid4().hex
    with JOB_LOCK:
        JOBS[key]=mesh
        while len(JOBS)>MAX_JOBS:JOBS.popitem(last=False)
    return key

def get_job(key):
    with JOB_LOCK:return JOBS.get(key)



def encode_image(image):
    if image is None:return None
    ok,buff=cv2.imencode('.png',image)
    if not ok:raise ValueError('Image encoding failed')
    return 'data:image/png;base64,'+base64.b64encode(buff).decode('ascii')

@app.get('/')
def index():return render_template('index.html')

@app.get('/api/health')
def health():return jsonify(status='ok',pipeline='available',reference_available=REFERENCE_PATH.is_file(),mesh_available=(ROOT/'cv_modules'/'lighting_3d.py').is_file())

@app.get('/api/reference')
def reference():
    if not REFERENCE_PATH.is_file():return jsonify(error='Reference image not found'),404
    return send_file(REFERENCE_PATH,mimetype='image/png')


def samples():
    result=[]
    if REFERENCE_PATH.is_file():result.append(('reference.png',REFERENCE_PATH,'Reference'))
    for cls in ('good','bent','color','flip','scratch'):
        directory=DATA/'test'/cls
        for f in sorted(directory.glob('*.png'))[:8]:
            if f.is_file():result.append((f'test/{cls}/{f.name}',f,cls))
    return result

@app.get('/api/samples')
def sample_list():return jsonify(samples=[dict(id=k,label=c,name=f.name) for k,f,c in samples()])

@app.get('/api/sample')
def sample():
    key=request.args.get('id','')
    for k,path,_ in samples():
        if k==key:return send_file(path,mimetype='image/png')
    return jsonify(error='Sample unavailable'),404

@app.post('/api/inspect')
def inspect():
    f=request.files.get('image')
    if not f or not f.filename:return jsonify(error='No image uploaded'),400
    raw=f.read(10*1024*1024+1)
    if not raw:return jsonify(error='Empty image file'),400
    if len(raw)>10*1024*1024:return jsonify(error='Maximum image size is 10 MB'),413
    try:
        image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
    except cv2.error:image=None
    if image is None:return jsonify(error='Invalid image file'),400
    if image.shape[0]*image.shape[1]>30_000_000:return jsonify(error='Image dimensions too large'),400
    try:params=parse_params(request.form)
    except ValueError as e:return jsonify(error=str(e)),400
    try:
        start=time.perf_counter();result=run(image,params);elapsed=(time.perf_counter()-start)*1000
        from member5_v6 import evaluate as evaluate_v6
        result['v6']=evaluate_v6(result)
        elapsed=(time.perf_counter()-start)*1000
        stages={k:encode_image(v) for k,v in result.pop('stages').items()}
        result['alignment']={k:v for k,v in result['alignment'].items() if k!='aligned'}
        mesh=result.pop('mesh'); payload=None; job=None
        if mesh is not None:
            from member5_mesh import serialize
            payload=serialize(mesh);job=remember(mesh)
        return jsonify(success=True,filename=Path(f.filename).name,processing_time_ms=round(elapsed,2),stages=stages,mesh_available=mesh is not None,mesh=payload,mesh_job=job,**result)
    except Exception:
        app.logger.exception('Inspection failed');return jsonify(error='Image inspection failed; see local server log'),500

@app.post('/api/relight')
def relight():
    body=request.get_json(silent=True)
    if not isinstance(body,dict) or not isinstance(body.get('job'),str):return jsonify(error='Invalid request'),400
    mesh=get_job(body['job'])
    if mesh is None:return jsonify(error='Mesh expired; run inspection again'),404
    from member5_mesh import shade,pack,metrics
    try:
        mode=body.get('mode','directional')
        if not isinstance(mode,str):raise ValueError('Invalid lighting mode')
        rgb=shade(mesh,mode,body.get('params',{}))
        return jsonify(colors=pack(rgb,'u1'),lighting=metrics(rgb),mode=mode)
    except ValueError as e:return jsonify(error=str(e)),400

@app.post('/api/mesh/ply')
def mesh_export():
    body=request.get_json(silent=True)
    if not isinstance(body,dict) or not isinstance(body.get('job'),str):return jsonify(error='Invalid request'),400
    mesh=get_job(body['job'])
    if mesh is None:return jsonify(error='Mesh expired; run inspection again'),404
    from member5_mesh import ply
    try:
        mode=body.get('mode','directional')
        if not isinstance(mode,str):raise ValueError('Invalid lighting mode')
        data=ply(mesh,mode,body.get('params',{}))
        return send_file(BytesIO(data),mimetype='application/octet-stream',as_attachment=True,download_name=f'smartpart-{mode}.ply')
    except ValueError as e:return jsonify(error=str(e)),400

@app.errorhandler(413)
def too_large(error):return jsonify(error='Upload too large (10 MB image limit)'),413

if __name__=='__main__':app.run(host='127.0.0.1',port=5000,debug=False)
