"""CPU unit tests for the P08 candidate treatment rules. No simulator."""
import ast
from pathlib import Path
from collections import Counter
import json
import numpy as np
from .candidate_math import MENU, ORDER, correction, gradient, first_event, compare_clock


def run():
    # Compile the frozen J6 numeric function only, avoiding model or physics imports.
    path = Path(__file__).parents[1]/'p06j'/'impact'/'landing.py'
    tree = ast.parse(path.read_text(encoding='utf8'))
    code = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='correction')
    ctx = {'np':np}
    exec(compile(ast.Module([code],type_ignores=[]),str(path),'exec'),ctx)
    rng = np.random.default_rng(815)
    for _ in range(1024):
        h,v,az = rng.uniform([-.01,-1.,-40.],[.025,.1,35.])
        args = (h,v,rng.normal(size=2),az,True,True)
        assert np.array_equal(correction(*args,.014),ctx['correction'](*args))
        early = correction(*args,.018)
        assert 0<=early[2]<=22 and np.linalg.norm(early[:2])<=14.00000001
    assert correction(.016,-.1,np.ones(2),-5.,True,True,.018).any()
    assert not correction(.016,-.1,np.ones(2),-5.,True,True,.014).any()
    assert len(MENU)==6 and len(ORDER)==7 and set(ORDER)==set(MENU)|{'twin'}
    old,new = np.array([0,3]),np.array([1,2])
    for n in (4,10,12):
        for j in range(1,n):
            c = np.ones((n,4),bool)
            c[:j,new] = False
            q = rng.normal(size=12*(2*n+1))
            original = q.copy()
            def delta(arm):
                g = gradient(q,c,old,new,j,np.array([120.,0.,0.,40.]),.2,*MENU[arm][2:])
                assert np.array_equal(q,original) and np.array_equal(q[:12*(n+1)],g[:12*(n+1)])
                d = (g-q)[12*(n+1):].reshape(n,4,3)
                assert not d[:,:,:2].any()
                return d[:,:,2]
            assert not delta('base').any()
            assert np.allclose(delta('joint'),delta('load')+delta('share'))
            assert np.allclose(delta('share').sum(axis=1),0.)
            assert np.all(delta('share')[:min(j,2),0]>0) and not delta('share')[j:].any()
            assert np.all(delta('load')[j,new]>0) and not delta('load')[:j].any()
            assert not delta('load')[j+2:].any()
    post = np.zeros((2600,4))
    post[100,0],post[201,3],post[2500,3]=180.,240.,250.
    def event(t):
        return first_event([dict(old=[0,3],lift_ms=0,confirmed_ms=t)],post)
    assert event(None) is None
    assert event(40.4)['peak_ms']==20.2 and not event(40.4)['risk_gt180_N']
    assert event(520)['peak_N']==240. and event(520)['risk_gt180_N']
    r = dict(completed=True,observed=2600,first_event=event(40.4))
    s = dict(r,first_event=event(520))
    diff = dict(observed_differences=dict(applied_ctrl=dict(first_ms=520.),raw_fz=dict(first_ms=520.2)))
    pair = compare_clock(r,s,diff,250)
    assert pair['risk_changed'] and pair['command_before_both'] and not pair['reaction_before_both']
    print('J6 equivalence, bounds, MPC gradient locality, pre-confirmation cut and release clocks passed')
    from .candidate import config
    from .native import design
    cells = Counter()
    for i in range(900,948):
        cfg = config(f'P04-dev-P8-c-{i}',i)
        assert cfg['domain']==design(i,{})['domain'] and cfg['planned']==14 and cfg['positions']==12
        json.dumps(cfg,allow_nan=False)
        cells[(cfg['medium'],cfg['route'],cfg['profile'],bool(cfg['load_kg']))]+=1
    assert len(cells)==16 and set(cells.values())=={3}
    print('48 matching native domains, 16 cells x 3, 576 positions plus 96 twin replays')


if __name__=='__main__':
    run()
