"""E07. One target per actual non-WAIT diagonal. No recorded command at forecast tick."""
import os, json,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from p03.f_clock import JOBS,tick,sha,LEGS
from p03.odom import estimate,geometry
from p02x.resident import read,put,head,FLAGS
B=Path('/root/autodl-tmp')
F02=B/'MCP-RL-p03-17722c759943/work/p03/F02'
F04=B/'MCP-RL-p03-f61fd474c3d0/work/p03/F04'
F03=B/'MCP-RL-p03-2f077b2c8539/work/p03/F03'
OUT=Path('work/p03/P03-dev-E07-data')
CUTS=np.array([0,100,180,240,300,340])
LAGS=np.array([1,3,6,11,21,41,81,161,321])
OPTIONS=[0,1,3]
def sensors(q,v,cmd,gyro):
    # Idealized channels only. A command at i-1 was active during the completed interval.
    xy,R,rel,gate=estimate(q,v,cmd,gyro)
    _,jac=geometry(q.astype('d'))
    old=np.vstack([cmd[0],cmd[:-1]])
    tau=np.clip(60*(old-q)-5*v,-45.43,45.43)
    jz=np.einsum('ti,tki->tk',R[:,2],jac)
    normal=np.maximum(0,-jz*tau[:,2::3]/(jz**2+.02**2))
    height=rel[:,:,2]
    dh=np.diff(height,axis=0,prepend=height[:1])/.002
    motion=np.diff(xy,axis=0,prepend=xy[:1])/.002
    return dict(enc=np.c_[q,v,gyro].astype('f'),policy=cmd.astype('f'),
                pose=np.c_[height-height.min(1,keepdims=True),dh,motion].astype('f'),
                proxy=np.c_[normal,gate,tau[:,2::3]].astype('f'))
def trajectory(a):
    assert np.all(np.diff(np.rint(a[:,0]*500))==1)
    z=[a[:,i:j].copy() for i,j in ((8,20),(26,38),(38,50),(23,26))]
    data=sensors(*z)
    n=len(a)//2
    prefix=sensors(*(v[:n] for v in z))
    for key,val in data.items():assert np.isfinite(val).all() and np.allclose(val[:n],prefix[key],rtol=0,atol=1.e-6)
    return data
def samples(feat,k):
    ids=k+CUTS[:,None]//2-LAGS[None,:]
    assert ids.min()>0 and ids[-1,0]<len(feat['enc']) and np.all(ids[:,0]*2<2*k+CUTS)
    return {key:v[ids] for key,v in feat.items()}
def ledger():
    assert sha(F04/'physical.jsonl')=='758e9d39e9c4b7a09940ceb8f14ba559bf32c47b1eb84da44b84373273a61059'
    assert sha(F02/'events.jsonl')=='2f4b3cdecf307ccda7416b98399bce79bd8b3a0718f070ae27b3499389d95779'
    assert sha(F04/'manifest.json')=='5cdb4dce4a7972e7fa6714ac46633a5f6602c8542e57b2a1f035baab0a5d12d7'
    cmd=defaultdict(list)
    for r in map(json.loads,(F02/'events.jsonl').read_bytes().splitlines()):cmd[r['track']].append(r)
    label={}
    for r in map(json.loads,(F04/'physical.jsonl').read_bytes().splitlines()):
        key=(r['arm'],r['serial'])
        assert key not in label
        label[key]=r
    return cmd,label

def build():
    cmds,label=ledger()
    records=[];X=[];skip=[];sources={};wait=Counter();events=set()
    def add(tag,info,feat,k,proposal,targets,pair,start,load,confirmed,release,nxt,commit,terminal):
        assert proposal in OPTIONS and pair in [[0,3],[1,2]]
        inp=samples(feat,k)
        X.append(inp)
        records.append(dict(track=tag,**info,k=int(k),issue_s=start,proposed_pair=pair,observed_action=proposal,
          ids=targets,load_ms=load,confirmed_ms=confirmed,release_ms=release,next_issue_ms=nxt,
          commit_ms=commit,terminal=terminal))
    for tag,rows in sorted(cmds.items()):
        job,arm=tag.rsplit('-',1);path=JOBS/job/arm
        inp=path/'trajectory.npz';a=np.load(inp)['control'];x=trajectory(a)
        result=read(path/'result.json')
        assert result['code']=='60f305f6ac67fc4b48385e779f6b97b5cc23cca7'
        lifts=[e for e in map(json.loads,(path/'w55-f/contact-events.jsonl').read_bytes().splitlines()) if e['kind']=='liftoff_committed']
        orders=[e for e in result['events'] if e['event']=='option_issued']
        assert len(rows)==len(orders)
        terminal=result['reason']
        sources[tag]=dict(trajectory=sha(inp),events=sha(path/'w55-f/contact-events.jsonl'),
                          result=sha(path/'result.json'),prefix=result['source_prefix_sha256'],end=terminal)
        for i,(c,o) in enumerate(zip(rows,orders)):
            k=tick(o['t'])-tick(a[0,0]);ms=2*k
            assert ms==c['issue_ms'] and c['mode']==o['option']
            key=(tag,c.get('lift_serial'))
            if c['wait']:
                wait[arm[-2:]]+=1
                skip.append(dict(track=tag,ms=ms,reason='WAIT',planned=o.get('wait_s'),duration=rows[i+1]['issue_ms']-ms if i+1<len(rows) else None))
                continue
            if key not in label:
                skip.append(dict(track=tag,ms=ms,reason='no_unique_lift',terminal=terminal));continue
            y=label[key];l=lifts[key[1]];ids=l['target_event_ids']
            assert len(set(ids))==2 and y['issue_ms']==ms and y['owner']==o['option']
            assert not any((tag,u) in events for u in ids)
            events.update((tag,u) for u in ids)
            reason='short_prefix' if ms<650 else 'short_followup' if c['followup_ms']<1000 else None
            if reason or y['fz10_40'] is None:
                skip.append(dict(track=tag,ms=ms,reason=reason or 'unobserved',terminal=terminal,
                    followup=c['followup_ms'],ids=ids,load_ms=y['fz10_40'],pair_agrees=o['pending_pair']==y['pair']));continue
            assert o['pending_pair']==y['pair'] and {LEGS[j] for j in y['pair']}==set(l['legs'])
            nxt=rows[i+1]['issue_ms']-ms if i+1<len(rows) else None
            add(tag,dict(domain='W63',parent=job,fold=int(result['specimen']),arm=arm,serial=key[1]),
                x,k,o['option'],ids,o['pending_pair'],o['t'],y['fz10_40'],y['confirmed'],y['release'],nxt,c['commit_ms'],terminal)
        put(OUT/'status.json',dict(state='extract',tracks=len(sources),included=len(records)))
    assert len(events)==2*len(label) and len(sources)==64
    seen=defaultdict(set)
    for r in records:seen[sources[r['track']]['prefix']].add(r['fold'])
    assert max(map(len,seen.values()))==1
    n=len(records)
    assert n==3474
    # Archived interventions never enter fitting, selection, normalization or the donor bank.
    for j in range(4):
        p=F03/f'parent-{j}';base=np.load(p/'approach/trajectory.npz')['control']
        parent=read(p/'result.json');assert parent['status']=='complete'
        for name,row in sorted(parent['branches'].items()):
            if not name.startswith('plant-'):continue
            branch=p/name
            r=read(branch/'result.json');assert r['valid'] and sha(p/'parent.json')==r['parent_sha256']
            assert sha(branch/'clock.npz')==r['clock_sha256']
            a=np.vstack([base,np.load(branch/'trajectory.npz')['control']])
            k=len(base);assert tick(a[k,0])==tick(r['clock_origin_s'])
            y=r['clock_ms'];o=r['events'][0]
            assert o['option']==dict(quick=0,protect=1,lateral=3)[r['move']] and o['pending_pair']==y['pair']
            tag=f'F03-{j}-{name}'
            add(tag,dict(domain='F03',parent=str(j),arm=r['continuation'],fold=-1,serial=0,move=r['move']),
                trajectory(a),k,o['option'],y['target_event_ids'],o['pending_pair'],o['t'],y['load'],y['confirmed_pair'],
                y.get('release'),y.get('next_option'),y['first_commit'],r['stop'])
            sources[tag]=dict(trajectory=sha(branch/'trajectory.npz'),result=sha(branch/'result.json'),
                              prefix=sha(p/'approach/trajectory.npz'),clock=sha(branch/'clock.npz'))
    assert len(records)==n+36
    arrays={s:np.stack([v[s] for v in X]) for s in X[0]}
    np.savez(OUT/'sensors.npz',**arrays)
    put(OUT/'records.json',records);put(OUT/'excluded.json',skip);put(OUT/'sources.json',sources)
    times={}
    for cut in CUTS:
        counts=Counter()
        for r in records[:n]:
            counts['load_already']+=int(r['load_ms']<=cut)
            counts['confirmation_already']+=int(r['confirmed_ms'] is not None and r['confirmed_ms']<=cut)
            counts['next_already']+=int(r['next_issue_ms'] is not None and r['next_issue_ms']<=cut)
            counts['still_at_risk']+=int(r['load_ms']>cut)
            counts['still_actionable_20ms']+=int(r['load_ms']>cut and r['next_issue_ms'] is not None and r['next_issue_ms']>=cut+20)
        times[str(cut)]=dict(counts)
    return dict(id=OUT.name,source=head(),records=len(records),unique_W63=n,F03=36,excluded=dict(Counter(t['reason'] for t in skip)),
        total_commands=sum(map(len,cmds.values())),waits=dict(wait),source_count=len(seen),clock=times,
        release_unobserved=sum(x['release_ms'] is None for x in records[:n]),cutoffs=CUTS.tolist(),state='done',
        hashes={name:sha(OUT/name) for name in ['sensors.npz','records.json','excluded.json','sources.json']},
        scope='Conditional on complete prefix and 1s follow-up. 20ms is a sensitivity budget, not measured inference time.',
        passed=False,**FLAGS)
if __name__=='__main__':
    assert os.environ['CODEX_HOOK']=='0' and os.getenv('W61_SLOTS')
    OUT.mkdir(exist_ok=False,parents=True)
    put(OUT/'issued.json',dict(source=head(),started=time.time(),**FLAGS))
    summary=build();put(OUT/'summary.json',summary);put(OUT/'status.json',summary);print(json.dumps(summary))
