"""Resolve the untouched suffix of a frozen J6 assignment, never repeat an issued branch."""
from pathlib import Path
from p02x.resident import POOL,ROOT,read
from p04.native_review import sha,check
from .plan import key,spec
OLD='20933f08877e7fec87168269c234a8b1cdf88d6e'
OLD_ROOT=ROOT.parent/('MCP-RL-p04-'+OLD[:12])
SEAL='36802c4944b1e4ac661e09913c12f422c3980639d5b54976c30d7d7844a68414'
def original(i):
    old=key('panel',i);folder=OLD_ROOT/'work/p04'/old
    j=POOL/'jobs'/(old+'.json')
    if i not in (5,49):
        check(not j.exists() and not folder.exists() and
              not list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+old+'.issued')),'already dispatched')
        return None,None
    prev=read(j)
    check(prev['runtime']==str(OLD_ROOT) and prev['state']=='ended' and not prev['exit_code']
          and prev['job']==old and (folder.parent/(old+'.issued')).read_text().strip()==OLD,'original ticket')
    r=read(folder/'result.json')
    if i==49:check(sha(folder/'result.json')==SEAL,'49 source binding')
    check(r['id']==old and r['source']==OLD and r['status']=='command_failure' and r['blocked'],'unexpected predecessor')
    check(r['planned']==12 and r['unissued']+len(r['rows'])==12,'original denominator')
    if i==49:check(set(r['rows'])=={'short_brake-lf','hidden_hold-lf'},'49 original branches')
    reject=[]
    for label,v in r['rows'].items():
        path=folder/label
        b=read(path/'result.json')
        check(b['parent_sha256']==sha(folder/'parent.json') and v['clock_sha256']==b['clock_sha256']==sha(path/'signals.npz')
              and v['hard_verified'] and not v.get('hold_violation') and not v.get('unbound_lift_ticks'),'unrelated refusal')
        if v['completed'] and not v['port_verified']:
            check(not v['success'] and v['applied_margin_rad']<0 and v['failure_class']=='hard_or_port_failure','bad refusal')
            reject.append(label)
    check(len(reject)==1,'expected one terminal port-failed branch')
    return folder,r
def assignment(i):
    cfg=spec('panel',i)
    folder,r=original(i)
    used=set(r['rows']) if r else set()
    pairs=[(a,c) for a,cards in cfg['batches'] for c in cards]
    check(used=={c+'-'+a for a,c in pairs[:len(used)]},'issued set is not a prefix')
    batches=[]
    for arm,cards in cfg['batches']:
        keep=[c for c in cards if c+'-'+arm not in used]
        if keep:batches.append((arm,keep))
        for c in keep:
            label=c+'-'+arm
            if folder:check(not (folder/label).exists() and not (folder/(label+'.error')).exists(),'orphan record')
    cfg.update(stage='rest',protocol='P04-dev-J6-rest',planned=len(pairs)-len(used),batches=batches,
               arms=[a for a,_ in batches],predecessor=None if not r else dict(path=str(folder),
               receipt_sha=sha(folder/'result.json'),retained=sorted(used)),strict_before_write=True)
    cfg['domain']['id']=key('rest',i)
    check(cfg['planned']>0,'no work')
    return cfg

def retained(cfg,parent):
    if not cfg.get('predecessor'):return {}
    pin=cfg['predecessor'];path=Path(pin['path'])
    check(sha(path/'result.json')==pin['receipt_sha'] and
          read(path/'parent.json')['stamp']==read(parent/'parent.json')['stamp'],'original state mismatch')
    return {k:path/k for k in pin['retained']}
