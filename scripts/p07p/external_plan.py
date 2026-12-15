"""Immutable P7X registry and training-chain readback. No learned value used for cohort selection."""
import math,json,hashlib
from pathlib import Path
from p02x.resident import POOL,ROOT,read
ORIGIN='792db30258079f79e528f7cbc3c2a3ed061442b0'
PILOT='8a1d227f0e49ef46e8005b9bd47203f3499f847a'
TRAIN=ROOT.parent/('MCP-RL-p04-'+ORIGIN[:12])/'work/p04'
J=POOL/'jobs'
RESULT=TRAIN/'P04-dev-P7-update-03/result.json'
SEED=7149214
INDEX=list(range(700,764))
CARD={'short_brake':250,'hidden_hold':750}
# Each arm differs by at least one executable operation: wait, trained mean shift,
# observation mask, missing-indicator, sampling, or the native frozen policy.
# Columns: bounded wait, learned conditional, stale vertical, missing bit, paired noise.
ARMS={
    'fixed':None,
    'i0':(0,0,0,0,1),'i1':(0,1,0,0,1),
    'w0':(1,0,0,0,1),'w1':(1,1,0,0,1),
    'm0':(1,0,1,1,1),'m1':(1,1,1,1,1),
    'stale':(1,1,1,0,1),'marker':(1,1,0,1,1),
    'mean_i1':(0,1,0,0,0),'mean_w1':(1,1,0,0,0),'mean_w0':(1,0,0,0,0)}
def key(i):return f'P04-dev-P7X-x-{i:03d}'
def chk(flag,label):
    if not flag:raise RuntimeError(label)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def factors(i):
    chk(i in INDEX,'P7X index')
    b,s=divmod(i-700,16)
    soft,rev,load,wire=[int((s>>k)&1) for k in range(4)]
    return dict(block=b,soft=soft,reverse=rev,offset=load,wire=wire,
        low_mu=(soft+rev+load+wire+b)%2,side=1 if (soft+rev+wire+b//2)%2==0 else -1)
def prior():
    path=TRAIN/'P7-queue/status.json';d=read(path)
    chk(d['source']==ORIGIN and d['plan']==sha(path.parent/'plan.json'),'changed training registry')
    if d.get('issues') or d.get('outcome')=='inspect':
        raise RuntimeError('P7 upstream requires reconciliation')
    if not d.get('finished'):return None
    chk(d.get('outcome')=='complete' and not d['active'] and d['done']==len(d['rows'])==54,'P7 incomplete')
    credits=[];v4=None
    for k,row in sorted(d['rows'].items()):
        src=PILOT if k=='P04-dev-P7-h-000' else ORIGIN
        root=ROOT.parent/('MCP-RL-p04-'+src[:12])
        file=J/(k+'.json');receipt=root/'work/p04'/k/'result.json'
        chk(row['stage']=='done' and sha(file)==row['lease_sha'] and sha(receipt)==row['receipt_sha'],
            'P7 signed receipt '+k)
        ticket=read(file)
        chk(ticket['runtime']==str(root) and ticket['state']=='ended' and ticket['exit_code']==0
             and ticket['job']==k and (receipt.parent.parent/(k+'.issued')).read_text().strip()==src,'P7 lease')
        if k.startswith('P04-dev-P7-update-'):
            v=read(receipt);b=int(k[-2:]);w=v['weights']
            chk(not v.get('blocked') and v['batch']==b and v['n']>=2 and v['source']==ORIGIN and
                w['version']==min(4,b+1) and len(v['inputs'])==8,'checkpoint chain')
            if b<4:
                chk(v['status']=='learned' and v['accepted_steps']>0 and not v['heldout'] and
                    all(x['max_joint_KL']<=.012 for x in v['history'] if x['accepted']),'P7 training KL')
                if b==3:v4=digest(w)
            else:
                chk(v['heldout'] and v['status']=='evaluation' and v['accepted_steps']==0 and digest(w)==v4,
                    'frozen evaluation changed')
            credits.append(dict(batch=b,weights=digest(w),receipt=sha(receipt),accepted_steps=v['accepted_steps']))
    chk(len(credits)==6 and v4 and sha(RESULT)==credits[3]['receipt'],'no generation four')
    w=read(RESULT)['weights']
    chk(len(w['gate'])==10 and len(w['move'])==4 and all(len(row)==12 for row in w['move']),'actor shape')
    chk(all(math.isfinite(v) for row in [w['gate'],*w['move']]for v in row),'infinite weights')
    return dict(weights=v4,checkpoint=sha(RESULT),batches=credits,training_registry=d['plan'],
                prior_receipts=54,selector='fixed update-03 only; no score ranking')
