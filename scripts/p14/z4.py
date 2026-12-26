"""Keep the actual Z3 execution records and recover the missing proposal traces."""
from .common import *
from . import z,z3,s,o_sim as sim
from pathlib import Path
import numpy as np
LABEL='P14Z4'
D=W/LABEL
PREFIX='P04-dev-PX14Z4-'
PLAN=ROOT/'experiments/terrain_memory/p14/z4-protocol.json'
REG=PLAN.with_name('z4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
END=PREFIX+'summary'
PRIOR=BASE/('MCP-RL-p04-'+CFG['Z3'][:12])/'work/p04'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in z.PARENTS:add(rows,job(i),'control',['retest',i],33,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),original=sha(z3.REG),frozen=sha(z3.PLAN),lib=sha(z3.LIB),head=sha(z3.HEAD))
def verify(v):check(all(v[k]==t for k,t in binding().items()),'Z4 config')
def await_inputs(report):
    z3.await_inputs(z3.binding())
    old=read(PRIOR/z3.LABEL/'boundary.json')
    check(old['source']==CFG['Z3']and old['protocol']==report['frozen'] and old['registry']==report['original'] and
          old['lib']==report['lib'] and old['weights']==report['head'],'Z3 equivalence')
    status=read(PRIOR/z3.LABEL/'status.json')['tasks']
    check(sorted(k for k,v in status.items()if v['stage']=='error')==[z3.job(i)for i in CFG['stopped']],'Z3 failures')
    for i in CFG['stopped']:
        key=z3.job(i)
        path=PRIOR/key
        r=read(path/'result.json')
        check(r['blocked']and 'IndexError'in r['error']and "field=r['field']"in r['error']and
              len(list(path.glob('*.npz')))==32,'Z3 failure definition')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    if r['kind']=='control':
        i=r['args'][1]
        if i in CFG['stopped']and not (PUB/'complete'/(z3.job(i)+'.json')).is_file():return False
    others=0
    for name in ['V4','V3']:
        path=BASE/('MCP-RL-p04-'+CFG[name][:12])/'work/p04'/('P14'+name)/'latest.json'
        others+=len(read(path).get('active',[]))
    return len(active)+others<int(os.getenv('P14_CPU_WORKERS','15'))
def provider(i):
    def write(file,a,tr,e,r):
        reuse=False
        if i in CFG['stopped']:
            key=z3.job(i);f=PRIOR/key/file.name
            proof=read(PUB/'complete'/(key+'.json'))
            check(proof['source']==CFG['Z3'] and len(proof['assets'])==1,'Z3 proof')
            with np.load(f)as prior:
                q=prior['command'];same=np.array_equal(tr[:,37:49],q)
                if same:
                    # Only solve time is not expected to be identical. Preserve the old bytes.
                    for name,actual in [('state',tr[::5,:37]),('ref',r[::5]),('events',tr[:,73:88]),('foot_xyz',tr[::5,100:112]),
                       ('observer',e[:,:35]),('patch',e[:,36:61]),('leg',e[:,88:112]),('demand',tr[::5,61:73]),('requested_torque',tr[::5,49:61])]:
                        v=prior[name];check(np.array_equal(actual.astype(v.dtype),v),'Z3 recovery '+name)
                    j=[k for k in range(16) if k!=4]
                    check(np.array_equal(tr[:,112:128].astype('f4')[:,j],prior['checks'][:,j]),'Z3 non-time checks')
                    reuse=True
                a.update(legacy_identical=same,legacy_job=key,legacy_asset=proof['assets'][0]['id'],
                         legacy_sha256=sha(f),legacy_ctrl_hash=z3.p.hash_rows(q))
        if reuse:a.update(trajectory_sha256=a['legacy_sha256'],origin=a['legacy_job'])
        else:sim.save(file,a,tr,e,r)
        # Flush each result before the next rollout. The old proposal logs were not recoverable from command files.
        with (file.parent/'recorded.jsonl').open('a')as log:log.write(json.dumps(a,allow_nan=False)+'\n')
    return write
def run(out,row,rev):
    if row['kind']=='summary':
        groups=[s.get(k)for k in row['needs']]
        obj=z3.report(groups);n=0
        original=[v for g in groups for v in g['arms'] if 'legacy_identical'in v]
        check(len(original)==192,'recovery pairs')
        obj.update(old_trajectories=len(original),raw_reused=sum(v['legacy_identical']for v in original),
             earlier_attempts=198,source_protocol=CFG['Z3'])
    else:
        i=row['args'][1];obj=z3.control(out,i,provider(i));n=obj['physical']
        check(n==33 and len(obj['arms'])==64 and len((out/'recorded.jsonl').read_text().splitlines())==32,'Z4 record count')
    put(out/'data.json',obj)
    return dict(status='measured',positions=row['positions'],physical=n,digest=sha(out/'data.json'))
