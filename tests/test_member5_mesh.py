"""Tests against the actual Member 4 API, when installed."""
import numpy as np
import pytest
import base64
from io import BytesIO

m = pytest.importorskip('member5_mesh')

@pytest.fixture(scope='module')
def mesh():
    gray=np.tile(np.arange(512,dtype=np.float32)%256,(512,1)).astype(np.uint8)
    return m.build(gray)


def test_geometry(mesh):
    assert mesh['vertices'].shape==(65536,3)
    assert mesh['faces'].shape==(130050,3)
    assert mesh['normals'].shape==mesh['vertices'].shape
    assert np.isfinite(mesh['vertices']).all()
    assert mesh['faces'].min()>=0 and mesh['faces'].max()<65536


def test_real_lighting(mesh):
    colors=[m.shade(mesh,k) for k in m.DEFAULTS]
    for rgb in colors:assert rgb.shape==(65536,3) and rgb.dtype==np.uint8
    assert not np.array_equal(colors[0],colors[1])
    assert not np.array_equal(colors[1],colors[2])
    assert not np.array_equal(colors[0],m.shade(mesh,'directional',{'ambient':0}))


def test_serialization_and_export(mesh):
    p=m.serialize(mesh)
    assert len(base64.b64decode(p['vertices']))==65536*3*4
    assert len(base64.b64decode(p['faces']))==130050*3*4
    assert len(base64.b64decode(p['colors']))==65536*3
    b=m.ply(mesh,'spot',{}).replace(b'\r\n', b'\n')
    assert b.startswith(b'ply\nformat ascii 1.0\n')
    header,body=b.split(b'end_header\n',1)
    assert b'element vertex 65536' in header and b'element face 130050' in header
    assert len(body.splitlines())==65536+130050

@pytest.mark.parametrize('mode,params',[('wrong',{}),('directional',{'direction':[0,0,0]}),('point',{'ambient':float('nan')}),('spot',{'inner_deg':50,'outer_deg':40}),('point',{'unknown':1})])
def test_invalid_light(mode,params):
    with pytest.raises(ValueError):m.validate(mode,params)


def test_api_relight_and_expiry(mesh):
    from web.app import app,remember
    client=app.test_client()
    assert client.post('/api/relight',json={'job':'missing'}).status_code==404
    job=remember(mesh)
    r=client.post('/api/relight',json={'job':job,'mode':'point','params':{}})
    assert r.status_code==200
    assert len(base64.b64decode(r.json['colors']))==65536*3
    assert client.post('/api/relight',json={'job':job,'mode':'spot','params':{'inner_deg':70}}).status_code==400
    r=client.post('/api/mesh/ply',json={'job':job,'mode':'spot','params':{}})
    assert r.status_code==200 and r.data.splitlines()[0]==b'ply'
