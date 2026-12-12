"""Member 5 adapter for Eman's existing height-map and illumination functions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import math
import numpy as np
from cv_modules import lighting_3d as team

SHADERS = {'directional': team.shade_directional, 'point': team.shade_point, 'spot': team.shade_spot}
DEFAULTS = {
    'directional': dict(direction=[-.5,-.5,.7], light_color=[1,.98,.94], ambient=.18,diffuse_weight=.72,specular_weight=.30,shininess=24),
    'point': dict(light_pos=[160,160,180],light_color=[.95,.97,1],ambient=.12,diffuse_weight=1.15,specular_weight=.45,shininess=32,attenuation_ref=220),
    'spot': dict(light_pos=[256,256,210],target_pos=[256,256,0],inner_deg=18,outer_deg=34,light_color=[1,.92,.80],ambient=.08,diffuse_weight=1.25,specular_weight=.50,shininess=36,attenuation_ref=240),
}

def build(gray, defects=None):
    # Keep Member 4's defaults and coordinate frame. No geometry reconstruction here.
    return team.build_height_mesh(gray, defect_mask=defects)


def validate(mode, raw):
    if mode not in DEFAULTS or not isinstance(raw,dict): raise ValueError('Invalid lighting mode or parameters')
    if set(raw)-set(DEFAULTS[mode]): raise ValueError('Unknown lighting parameter')
    p={**DEFAULTS[mode],**raw}
    ranges={'ambient':(0,2),'diffuse_weight':(0,3),'specular_weight':(0,3),'shininess':(1,128),'attenuation_ref':(1,1000),'inner_deg':(1,85),'outer_deg':(2,89)}
    def num(v,lo,hi):
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi: raise ValueError('Lighting parameter out of range')
        return float(v)
    for k,v in list(p.items()):
        if k in ranges:p[k]=num(v,*ranges[k])
        else:
            bounds=(0,1) if k=='light_color' else (-2,2) if k=='direction' else (-1024,1024)
            if not isinstance(v,(list,tuple)) or len(v)!=3:raise ValueError('Expected three vector components')
            p[k]=[num(x,*bounds) for x in v]
    if mode=='directional' and np.linalg.norm(p['direction'])<1e-6:raise ValueError('Light direction cannot be zero')
    if mode=='spot' and (p['inner_deg']>=p['outer_deg'] or np.linalg.norm(np.subtract(p['target_pos'],p['light_pos']))<1e-6):raise ValueError('Invalid spot cone or target')
    return p


def shade(mesh,mode='directional',params=None):
    p=validate(mode,{} if params is None else params)
    rgb=SHADERS[mode](mesh['vertices'],mesh['normals'],**p)
    if rgb.shape!=mesh['vertices'].shape or rgb.dtype!=np.uint8:raise ValueError('Unexpected team lighting output')
    return rgb


def pack(array,dtype):
    return base64.b64encode(np.ascontiguousarray(array,dtype=dtype).tobytes()).decode('ascii')


def metrics(rgb):
    lum=(rgb.astype(np.float32)/255)@np.array([.2126,.7152,.0722],dtype=np.float32)
    return dict(mean_luminance=round(float(lum.mean()),4),min_luminance=round(float(lum.min()),4),max_luminance=round(float(lum.max()),4))


def attach_display_mask(mesh, mask, hole_used=False):
    """Attach optional rendering visibility only; no changes to team geometry."""
    xy = np.rint(mesh['vertices'][:, :2]).astype(np.int64)
    inside = (xy[:,0]>=0)&(xy[:,0]<mask.shape[1])&(xy[:,1]>=0)&(xy[:,1]<mask.shape[0])
    visible = np.zeros(len(xy), dtype=np.uint8)
    visible[inside] = mask[xy[inside,1],xy[inside,0]] > 0
    mesh['display_visibility'] = visible
    mesh['display_hole_estimated'] = bool(hole_used)


def serialize(mesh):
    rgb=shade(mesh)
    return dict(vertices=pack(mesh['vertices'],'<f4'),faces=pack(mesh['faces'],'<u4'),colors=pack(rgb,'u1'),stats=mesh['stats'],defaults=DEFAULTS,mode='directional',lighting=metrics(rgb),format='base64-le-f32-u32-u8', visibility=pack(mesh['display_visibility'],'u1') if 'display_visibility' in mesh else None, hole_estimated=mesh.get('display_hole_estimated',False))


def ply(mesh,mode,params):
    rgb=shade(mesh,mode,params)
    with TemporaryDirectory(prefix='smartpart_ply_') as d:
        path=team.export_ply(Path(d)/'mesh.ply',mesh['vertices'],mesh['faces'],rgb,normals=mesh['normals'])
        return Path(path).read_bytes()
