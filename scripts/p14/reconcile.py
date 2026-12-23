"""Read-only recovery of P14A results rejected by the missing positions field.
Old tickets stay technical errors. The new evidence pack counts no new simulations.
"""
import hashlib
import numpy as np
from .common import BASE,POOL,PUB,check,sha,put,read,accounted
from . import a,b
from p04.delivery import closed
from p08.retire import verify_group
from p08.v3_barrier import verify_publication

A=b.A
ORIGINAL=b.AR
B='c533ec13fbbc03e0691f04adaf745fd41a64238d'
BW=BASE/('MCP-RL-p04-'+B[:12])/'work/p04'
SNAP={'A':'3a7fa74cbdd1bc2d03d2ee889af7e4154f1fbb9109b7653d0b1c4bf6b14c1ae0',
      'B':'f7b4724972b0b82432621bd1d32a211d7b97145032b5ffbf5a193d996c6b291d'}

def sealed():
    for tag,folder,rev,module in (('A',ORIGINAL,A,a),('B',BW,B,b)):
        d=folder/('P14'+tag)
        done=read(d/'complete.json')
        check(done['finished'] and done['phase']=='inspect' and done['source']==rev and
              done['results']==sha(d/'status.json')==SNAP[tag] and
              done['registry']==sha(module.REG),'old batch binding '+tag)
    check(not any(POOL.glob(b.PREFIX+'*.json')) and not any(BW.glob(b.PREFIX+'*.issued')),'B issued')
    state=read(ORIGINAL/'P14A/status.json')['tasks']
    failed={k for k,t in state.items() if t['stage']=='error'}
    check(len(failed)==13 and all(k.startswith(a.PREFIX+'control-') for k in failed),'wrong errors')
    check({k for k,t in state.items() if t['stage']=='done'}=={a.PREFIX+'legacy'},'old completion')
    for k,x in state.items():
        if x['stage']=='blocked':
            check(not (POOL/(k+'.json')).exists() and not (ORIGINAL/k).exists() and
                  not (ORIGINAL/(k+'.issued')).exists(),'unexpected issued '+k)
    check({p.stem for p in POOL.glob(a.PREFIX+'*.json')}==failed|{a.PREFIX+'legacy'},'lease inventory')
    return state

def verify_old(key,row,t,stream=True):
    folder=ORIGINAL/key
    lease=POOL/(key+'.json')
    rec=read(folder/'result.json')
    orig=read(folder/'control.json')
    accepted=read(ORIGINAL/'P14A/accepted'/lease.name)
    check(rec['id']==key and rec['source']==A and rec['registry']==sha(a.REG)
          and rec['status']=='technical_error' and rec['blocked'] and rec['simulation_only']
          and rec['positions']==row['positions']==3 and rec['arguments']==row['args']
          and rec['error'].strip().endswith('ValueError: registered denominator')
          and rec['predecessor']==sha(ORIGINAL/'P14A/boundary.json')
          and accepted['result']==t['result']==sha(folder/'result.json') and
          accepted['lease']==t['lease']==sha(lease),'wrong rejection '+key)
    check('positions' not in orig and not orig['blocked'] and orig['physical']==orig['passed']==3
          and orig['matched'] and orig['repeated'] and orig['steps']==300000,'incomplete group '+key)
    i,route=row['args']
    check(orig['parent']==14000+i and orig['bend']==(1-2*(i%2))*route and
          read(folder/'entry-check.json')['qualified'],'assignment drift')
    check(verify_publication(key,A,t['lease'])==t['assets'],'not published')
    rev,files=closed(lease)
    receipt=read(PUB/'complete'/lease.name)
    check(rev==A and len(receipt['assets'])==1,'unexpected parts')
    if stream:verify_group(files,receipt['assets'][0])
    hashes=[]
    evidence={}
    for arm in ('reference','shadow','zero'):
        d=folder/('run-'+arm)
        v=read(d/'result.json')
        check(v['arm']==arm and v['success'] and v['steps_verified'] and v['stop'] is None and
              v['steps']==100000 and v['ticks']==v['hard']['samples']==10000
              and v['hard']['rows']==1900000 and not v['hard']['bad_ticks'] and
              v['ratio']>=.9 and v['final_ratio']>=.5 and v['cross_m']<=.25 and
              v['lifts']==orig['lifts'] and (arm=='reference' or v['opportunities']>=2),'motion proof '+key)
        with np.load(d/'motion.npz',allow_pickle=False) as data:
            x=data['physical']
            check(len(x)==10000 and np.isfinite(x).all() and
                  hashlib.sha256(x.tobytes()).hexdigest()==v['trace_hash'] and
                  hashlib.sha256(x[:,38:50].tobytes()).hexdigest()==v['ctrl_hash'] and
                  np.all(data['ref'][:,3]>0),'trace corruption '+key)
        hashes.append((v['trace_hash'],v['ctrl_hash'],v['actor'],v['lifts'],v['clock']))
        evidence[arm]=dict(result=sha(d/'result.json'),motion=sha(d/'motion.npz'),
                           trace=v['trace_hash'],commands=v['ctrl_hash'],actor=v['actor'])
    check(hashes[0]==hashes[1]==hashes[2] and orig['motion_digest']==evidence['reference']['motion'],
          'trajectory mismatch')
    return dict(original_source=A,original_status=rec['status'],original_result=t['result'],
                lease=t['lease'],control=sha(folder/'control.json'),asset=receipt['assets'][0],
                arms=evidence,recovered=accounted(orig,3))

def recover(out):
    state=sealed()
    rows=a.build()
    data={}
    for k,t in sorted(state.items()):
        if t['stage']!='error':continue
        data[k]=verify_old(k,rows[k],t)
        print('verified existing group',k,flush=True)
    put(out/'recovered.json',data)
    return dict(status='reconciled',physical=0,prior_positions=39,prior_groups=len(data),
                file_sha=sha(out/'recovered.json'),original_status_snapshots=SNAP)
