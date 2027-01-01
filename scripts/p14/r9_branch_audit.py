"""Reconstruct R9 action opportunity from the accepted gate, validation and intervention tables."""
from collections import Counter, defaultdict
from . import r9 as p
from .common import sha,check,read
from .r9_forecast import REV
import json
import numpy as np

W=p.ct.root(REV)

def get(k):
    return p.ct.verified(REV,p.LABEL,k)

def opportunities(key,scored):
    info=get(key)
    file=W/key/'set.npz'
    check(sha(file)==info['digest'],'branch set')
    with np.load(file,allow_pickle=False)as f:
        obs=f['q_valid'];ids=f['parents']; raw=f['original'][obs]>0; mask=f['keep'][obs]
    legal=raw&mask
    natural=legal[:,0,:].any(-1)
    can=legal.any((1,2))
    fixed=legal[:,:,0].any(-1)
    result=dict(planned=int(obs.size),reached=int(obs.sum()),missing=int((~obs).sum()),
        none=int((~raw.any((1,2))).sum()),blocked_only=int((raw.any((1,2))&~can).sum()),
        legal=int(can.sum()),natural=int(natural.sum()),only_active=int((can&~natural).sum()),
        fixed_post_oracle=int(fixed.sum()),natural0=int(legal[:,0,0].sum()),
        singleton=int((mask.sum(-1)==1).sum()),menu_sizes=dict(Counter(map(int,mask.sum(-1).ravel()))),
        same_mask=int((mask==mask[:,:1]).all((1,2)).sum()))
    check(result['legal']==info['opportunity']['passed_if_known'],'ceiling parity')
    if scored:
        net=[r for r in info['scores']if r['method']=='rnet']
        rows=np.arange(len(net));front=np.array([r['probe']for r in net])
        chosen=np.array([r['post']for r in net])
        check([(int(ids[i]),int(h))for i,h in np.argwhere(obs)]==[(r['parent'],r['field'])for r in net],'branch order')
        after=legal[rows,front]
        success=after[rows,chosen]
        check(np.array_equal(success,[r['qualified']for r in net]),'validation parity')
        result.update(front_miss=int((can&~after.any(1)).sum()),
            post_miss=int((after.any(1)&~success).sum()),selected=int(success.sum()),
            fixed_same_front=int(after[:,0].sum()),net_single=int((mask[rows,front].sum(1)==1).sum()),
            only_active_picked=int((success&~natural).sum()),net_pre_active=int((front!=0).sum()),
            net_post_change=int((chosen!=0).sum()))
        for name,ref in [('same_pre_keep',after[:,0]),('natural_keep',legal[:,0,0])]:
            result[name]=dict(gain=int((success&~ref).sum()),loss=int((ref&~success).sum()))
    return result

def alternatives():
    counts=defaultdict(Counter)
    links=defaultdict(list)
    for i in p.sim.BLOCKS['rescue']:
        for c in p.sim.cells('rescue'):
            job=get(p.key(i,c))
            check(job['entered'],'incomplete handover panel')
            for g in job['groups']:
                a={r['variant']:r for r in g['rows']}
                check(len(a)==11 and len({q['input_sha']for q in a.values()})==1,'matched intervention')
                for label in ['all',str(g['mission']['bend'])]:
                    x=counts[label]
                    x['n']+=1
                    for metric in ('qualified','all_pass'):
                        flags={k:r[metric]for k,r in a.items()}
                        base=flags['keep']
                        early=any(v for k,v in flags.items()if k.endswith('_prepare'))
                        late=any(v for k,v in flags.items()if k.endswith('_return'))
                        x[metric+'_keep']+=int(base)
                        x[metric+'_only_early']+=int(not base and early and not late)
                        x[metric+'_only_late']+=int(not base and late and not early)
                        x[metric+'_either']+=int(not base and late and early)
                        x[metric+'_all_fail']+=int(not any(flags.values()))
                        x[metric+'_vulnerable']+=int(base and not all(flags.values()))
                        x[metric+'_ceiling']+=int(any(flags.values()))
                    x['no_changed_command']+=int(len({r['ctrl_hash']for r in a.values()})==1)
                    x['different_actions_total']+=len({r['ctrl_hash']for r in a.values()})
                    for stem in p.CFG['actions'][1:]:
                        p0=a[stem+'_prepare'];p1=a[stem+'_return']
                        links[(label,stem,i)].append(int(p0['qualified'])-int(p1['qualified']))
    for label,x in counts.items():
        for stem in p.CFG['actions'][1:]:
            per=[float(np.mean(v))for (tag,k,i),v in links.items()if tag==label and stem==k]
            x[stem+'_timing']=p.j8.interval(per)
    return {k:dict(v)for k,v in counts.items()}

def exposure():
    out=defaultdict(Counter)
    for i in p.sim.BLOCKS['probe']:
        key=p.key(i);job=get(key);g=job['groups']
        check(len(g)==2,'probe pairing')
        f=g[0]['mission']['family'];count=out[f]
        sides=[]
        for h in (0,1):
            file=W/key/('field-'+str(h))/'trace.npz'
            check(sha(file)==g[h]['digest'],'probe trace')
            with np.load(file,allow_pickle=False)as z:
                sides.append(dict(zip(z['arms'].tolist(),z['events'][:,0])))
        for j in range(3):
            rec=[s['packet_'+str(j)+'_0'] for s in sides]
            count['pre_pairs']+=1
            count['pre_different']+=int(not np.array_equal(rec[0][:100],rec[1][:100]))
            if all(x[248]>0 and x[251]>0 for x in rec):
                count['post_pairs']+=1
                count['post_different']+=int(not np.array_equal(rec[0][100:196],rec[1][100:196]))
                count['action_different']+=int(rec[0][254]!=rec[1][254])
                count['misses']+=int(any(x[270] or x[271] for x in rec))
    return {k:dict(v) for k,v in out.items()}


def ceiling(rows, choices):
    """A single label per parent and direction versus a label per terrain."""
    n=0
    for parents in rows:
        vals=np.asarray([[r[c]for c in choices] for r in parents],dtype=int)
        n+=int(vals.sum(0).max())
    return n

def substitution_space():
    result={}
    for metric in ('qualified','all_pass'):
        table={}
        for i in p.sim.BLOCKS['rescue']:
            for c in p.sim.cells('rescue'):
                groups=get(p.key(i,c))['groups']
                check(len(groups)==2,'two terrain conditions')
                table[i,c]=[{r['variant']:r[metric]for r in g['rows']}for g in groups]
        actions=list(next(iter(table.values()))[0])
        entry=defaultdict(list)
        for (i,c),pair in table.items():entry[i].extend(pair)
        x=[r for group in table.values() for r in group]
        info=defaultdict(list)
        for (i,c),pair in table.items():
            each=ceiling([[r]for r in pair],actions)
            shared=ceiling([pair],actions)
            info[i].append((each-shared)/len(pair))
        out=dict(n=len(x),fixed_one=ceiling([x],actions),
                per_parent=ceiling(entry.values(),actions),
                per_parent_direction=ceiling(table.values(),actions),
                per_condition=ceiling([[r]for r in x],actions),
                benefit_of_separate_world_labels=p.j8.interval([float(np.mean(v))for v in info.values()]))
        out['timing']={}
        for when in ['_prepare','_return']:
            used=['keep']+[n for n in actions if n.endswith(when)]
            out['timing'][when]=dict(parent_direction=ceiling(table.values(),used),
                                      each=ceiling([[r]for r in x],used))
        result[metric]=out
    return result

if __name__=='__main__':
    print(json.dumps(dict(revision=REV,formal=False,train=opportunities(p.GATE,False),
        validation=opportunities(p.CHECK,True),actions=alternatives(),signals=exposure(),coverage=substitution_space()),indent=1,allow_nan=False))
