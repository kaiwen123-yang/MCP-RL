"""Synthetic contact-table regression for the actual P04 forecast functions.
No physics, world construction, controller updates, optimizers or D57 access.
The AST subset suppresses simulation imports. Footprint offsets are zeroed.
"""
import argparse,ast,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def code(path,keep):
    b=path.read_bytes()
    tree=ast.parse(b.decode('utf-8-sig'))
    result={}
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef) and node.name in keep:
            assert node.name not in result
            result[node.name]=node
    assert set(result)==set(keep)
    return result,hashlib.sha256(b).hexdigest()

def model(folder):
    paths={'core':'s1_w54_f_r52_backend.py','macro':'s1_w59_f_backend.py','b0':'w62/motion/b0.py','test':'p04/native_p3.py'}
    methods={'core':['quintic','curve','_forecast_events','_future_contact_feet'],
             'macro':['_forecast_events','_future_contact_feet','_pair_can_bear'],
             'b0':['add_to_swing','_forecast_events'],'test':['_forecast_events']}
    scope={'np':np}
    hashes={}
    previous='object'
    for key,rel in paths.items():
        funcs,hashes[rel]=code(folder/rel,methods[key])
        unit=ast.parse(f'class {key}({previous}):\n    pass')
        unit.body[0].body=[v for k,v in funcs.items() if k.startswith('_')]
        unit.body=[v for k,v in funcs.items() if not k.startswith('_')]+unit.body
        exec(compile(unit,rel,'exec'),scope)
        previous=key
    return scope['test'],hashes

def forecast(cls,entry,h):
    q=cls()
    t=0.;times=np.arange(15)*.025
    q.cfg={'contact_events':{'touch_confirm_s':.004,'search_speed_m_s':.20,'load_transfer_ramp_s':.05}}
    q.next_pair=np.array([0,3]);q.next_liftoff=.070
    q.transfer_start=.020
    q.w62_mode=None;q.forecasting_hold=h;q.moving=True
    q.confirmed=np.ones(4,bool);q.measured=np.ones(4,bool)
    q.event_mode=np.array(['stance']*4,dtype='<U10');q.swing=[None]*4
    q.radius=np.full(4,.022);q.model_data_root=np.array([0.,0.,.28]);q.macro_request=np.zeros(3)
    q.preference_pair=None
    q.nominal_feet_body=np.array([[.2,.13,-.258],[.2,-.13,-.258],[-.2,.13,-.258],[-.2,-.13,-.258]])
    q._foot_shift=lambda *a:(np.zeros(3),0.,False)
    feet=q.nominal_feet_body+q.model_data_root
    q.initial_landing=feet.copy()
    if entry=='committed':q.w62_mode=0
    if entry in ('swing','search'):
        q.transfer_start=None
        for leg in (1,2):
            q.confirmed[leg]=False;q.measured[leg]=False;q.event_mode[leg]=entry
            feet[leg,2]+=.018
            q.swing[leg]=dict(start=-.1,end=.1,landing=q.initial_landing[leg].copy(),rise=np.zeros((6,3)),fall=np.zeros((6,3)))
            q.swing[leg]['rise'][0]=feet[leg];q.swing[leg]['fall'][0]=feet[leg]
    mq={'feet':feet,'R':np.eye(3)}
    values=[]
    for v in (.2,.1):
        saved=(q.w62_mode,q.next_liftoff,q.transfer_start,q.measured.tobytes(),q.event_mode.tobytes())
        ct,xyz=q._future_contact_feet(t,times,mq,SimpleNamespace(v=np.array([v,0.,0.])))
        assert saved==(q.w62_mode,q.next_liftoff,q.transfer_start,q.measured.tobytes(),q.event_mode.tobytes())
        assert np.array_equal(ct[0],q.measured&(q.event_mode!='swing'))
        values.append((ct,xyz))
    return values

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scripts',type=Path,default=Path(__file__).resolve().parents[5]/'scripts')
    args=parser.parse_args()
    cls,hashes=model(args.scripts)
    out=dict(source_sha256=hashes,scope='synthetic contact tables, no simulation',interval_ms=25,cases={})
    for entry in ('clear','swing','search','committed'):
        a,b=forecast(cls,entry,False),forecast(cls,entry,True)
        g,gxyz=a[0];h,hxyz=b[0]
        assert np.array_equal(g[0],h[0])
        diff=np.flatnonzero(np.any(g!=h,axis=1))
        if entry=='clear':assert h.all() and diff[0]==3
        if entry in ('swing','search'):
            assert not h[0,1] and h[-1].all()
            assert np.array_equal(g[:5],h[:5]) and np.array_equal(gxyz[:5],hxyz[:5])
        if entry=='committed':
            assert not h[3,0] and not h[3,3] and h[3,1] and h[3,2]
            assert np.array_equal(g[:13],h[:13]) and h[13:].all()
        out['cases'][entry]=dict(guard=g.sum(1).tolist(),hold=h.sum(1).tolist(),
           first_change_ms=int(diff[0])*25 if len(diff) else None,
           planned_FL_end_change_when_v_halved_mm=float(np.linalg.norm(hxyz[-1,0]-b[1][-1][-1,0])*1000))
    print(json.dumps(out,indent=2))
    Path(__file__).with_name('H接触回归.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
