"""Recompute the P4 envelope, including a signed, terminal summary failure.

Use the forty unmodified P4 control receipts. Independently enumerate all
pre/post pairs. No new worker or replay and no change to published tickets.
"""
from . import p4,p,p3,q
from .common import *
from .report_round import write,save_csv,simple,DEST
import itertools,numpy as np
def check_parent(root,i,record):
    d,original=p4.old(i)
    assert d['spec']['parent']==record['parent']==i and record['source']==d['table']
    assert record['paired'] and record['replica']['identity'] and record['physical']==49
    h,a,b=record['replica']['index']
    assert record['replica']['replay']==record['replica']['original']==d['rows'][18*h+6*a+b]['ctrl_hash']
    last=root/p4.job(i)
    with np.load(last/'additional.npz')as z: extra=z['utilities']
    assert sha(last/'additional.npz')==record['added']
    assert len(record['rows'])==48 and len(d['rows'])==72
    for v,(h,a,b) in zip(record['rows'],itertools.product(range(4),range(3),range(6,10))):
        assert (v['field'],v['pre'],v['post'])==(h,a,b) and v['paired_prefix']
        assert (v['qualified'],extra[h,a,b-6])==p.loss(v) and v['utility']==extra[h,a,b-6]
        check(v['trajectory_sha256']==sha(last/(v['key']+'.npz')),'trajectory')
    return np.concatenate((original['utilities'],extra),axis=2)
def enumerate_bounds(y,kind,reported):
    rows=[];parent=[];pairs=list(itertools.product(range(3),range(10)))
    for j,tbl in enumerate(y):
        common=max(sum(k[a,b]for k in tbl) for a,b in pairs)
        after=max(sum(max(k[a])for k in tbl)for a in range(3))
        before=sum(max(k[a,b]for a,b in pairs)for k in tbl)
        parent.append([common,after,before])
        rows.append(dict(parent=p.PARENTS[j],metric=kind,fixed_for_parent=common,after=after,before=before,
                  extra_from_packet=after-common,impossible_fields=sum(not k.any() for k in tbl),
                  newly_possible=sum(not k[:,:6].any() and k.any()for k in tbl)))
    pair=max(pairs,key=lambda ab:y[:,:,ab[0],ab[1]].sum())
    np.testing.assert_allclose(np.array(parent).sum(0)/160.,[reported[k]for k in ('root','signal','omniscient')],atol=1.e-12)
    assert abs(reported['fixed']-y[:,:,pair[0],pair[1]].mean())<1.e-12
    assert abs(reported['fixed']-y[:,:,reported['best_fixed_pair'][0],reported['best_fixed_pair'][1]].mean())<1.e-12
    return rows
def run(rev):
    root=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    d=root/p4.LABEL
    meta=read(d/'boundary.json')
    status=read(d/'status.json');tasks=status['tasks']
    check(meta['source']==rev==status['source'] and meta['registry']==status['registry']==sha(p4.REG)
          and meta['protocol']==sha(p4.PLAN) and len(tasks)==41,'original protocol')
    ledger=[];trials=[];arr=[];A=[]
    for k,t in sorted(tasks.items()):
        f=root/k/'result.json'
        check(t['lease']==sha(POOL/(k+'.json'))and t['result']==sha(f),'receipt')
        r=read(f)
        check(r['source']==rev and r['id']==k and r['registry']==meta['registry'],'job identity')
        if k==p4.END:
            check(t['stage']=='error' and r['blocked']and r['positions']==0 and
                  'ValueError: index 19 is out of bounds for array with size 18'in r['error'],'known summary failure only')
            continue
        z=root/k/'data.json'
        check(t['stage']=='done'and r['digest']==sha(z) and r['physical']==r['positions']==49,'signed data')
        data=read(z)
        ledger.append([k,r['digest'],r['physical'],r['positions']])
        check(k==p4.job(data['parent']),'parent')
        A.append(check_parent(root,data['parent'],data))
        arr.append(data)
        trials.extend(dict(simple(a),job=k)for a in data['rows'])
    check([a['parent']for a in arr]==list(p.PARENTS),'P4 ordering and uniqueness')
    result=p4.report(arr,root)
    V=np.array(A)
    assert V.shape==(40,4,3,10) and np.isfinite(V).all()
    output=[]
    for kind,y in [('success',(V>0).astype(float)),('utility',V)]:
        output.extend(enumerate_bounds(y,kind,result['expanded'][kind]))
    result.update(original_terminal_error=True,recomputed_offline=True,origin=rev,
        summary_error_result_sha256=tasks[p4.END]['result'],proof='independent exhaustive enumeration, unchanged gate, 1920 fresh trajectories checked')
    saved=DEST/'p4';saved.mkdir(exist_ok=True)
    write(saved/'ledger.json',dict(source=rev,units=['job','data_sha256','physical','registered'],ledger=ledger,
                                    terminal_failure=p4.END,terminal_receipt=tasks[p4.END]['result']))
    write(saved/'summary.json',result)
    save_csv(saved/'trials.csv',trials);save_csv(saved/'bounds.csv',output)
    print('P4',result['permission'],result['changed'],result['changed_before_24'])
    for ver in ('previous','expanded'):
        for kind,t in result[ver].items():
            print(ver,kind,[round(t[k]*160,6)for k in ('fixed','root','signal','omniscient')],t['net_packet'],t['best_fixed_pair'],t['per_field_all_failed'])
if __name__=='__main__':run(sys.argv[1])
