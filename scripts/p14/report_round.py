"""One parent is the sampling unit, including for multiple paired surfaces."""
from .common import BASE,W,ROOT,PUB,POOL,read,sha,check
from pathlib import Path
from collections import Counter
import numpy as np,csv,json,sys,hashlib
from . import p,p2,p3,q,y,s,s2,x,z
DEST=ROOT/'results/terrain_memory/p14/round-20261226'
def save_csv(p,rows):
    with p.open('w')as stream:
        fields=sorted({k for d in rows for k in d})
        wr=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        wr.writeheader()
        for a in rows:
            wr.writerow(a)
def simple(d):return {k:v for k,v in d.items() if not isinstance(v,(dict,list))}
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def difference(v):
    d=np.array(v,dtype=float)
    if not len(v):return None
    idx=np.random.default_rng(262612).integers(len(d),size=(20000,len(d)))
    lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
    return dict(mean=d.mean().item(),low=lo.item(),high=hi.item(),down=int((d<0).sum()),up=int((d>0).sum()),n=len(d))
def pair(records,A,B,column='variant'):
    def indexed(tag):
        d={(a['parent'],a['speed'],a['route'],a.get('scene',a['terrain'])):a for a in records if a[column]==tag}
        check(len(d)==sum(a[column]==tag for a in records),'duplicate paired outcome')
        return d
    a=indexed(A);b=indexed(B);keys=sorted(a)
    check(len(a)>0 and set(keys)==set(b),'unpaired')
    rates={}
    for name in ['success','qualified']:
        delta={k:int(a[k][name])-int(b[k][name])for k in keys}
        ids=sorted({k[0]for k in keys})
        effects=[np.mean([d for k,d in delta.items()if k[0]==i])for i in ids]
        rates[name]=dict(a=sum(a[k][name]for k in keys),b=sum(b[k][name]for k in keys),gain=sum(d>0 for d in delta.values()),
                     loss=sum(d<0 for d in delta.values()),parent_delta=difference(effects))
    complete=[k for k in keys if not a[k]['stop']and not b[k]['stop']]
    return dict(left=A,right=B,pairs=len(keys),metrics=rates,common_complete=len(complete),
        common_delta={col:float(np.mean([a[k][col]-b[k][col]for k in complete])) if complete else None for col in
                      ['rmse','slip_m','work_J','projection_Nms','max_yield_m']})
def export(lane,rev):
    from . import q2,x2,x3,z2,p5,s3,s4,a2,j2,b2,c2,v2,v3,z3,v4,z4,v5,j3
    module={'s':s,'s2':s2,'y':y,'p2':p2,'p3':p3,'q':q,'z':z,'x':x,'q2':q2,'x2':x2,'x3':x3,'p5':p5,'z2':z2,'s3':s3,'s4':s4,'a2':a2,'j2':j2,'b2':b2,'c2':c2,'v2':v2,'v3':v3,'z3':z3,'v4':v4,'z4':z4,'v5':v5,'j3':j3}[lane]
    root=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    stage=root/module.LABEL
    meta=read(stage/'boundary.json')
    check(meta['source']==rev and meta['registry']==sha(module.REG),'frozen schedule')
    tasks=read(stage/'status.json')['tasks']
    check(tasks[module.END]['stage']=='done','scientific summary still incomplete')
    out=DEST/lane;out.mkdir(parents=True,exist_ok=True)
    ledger=[];rows=[];arr=[];summary={}
    for k,t in tasks.items():
        if t['stage']=='not_selected':continue
        check(t['stage']=='done' and t['lease']==sha(POOL/(k+'.json')) and t['result']==sha(root/k/'result.json'),'receipt')
        hit=read(root/k/'result.json');f=root/k/'data.json'
        check(hit['source']==rev and hit['digest']==sha(f),'result digest')
        d=read(f)
        ledger.append([k,hit['digest'],hit['physical'],hit['positions']])
        if k==module.END:summary=d
        if k.startswith(module.PREFIX+'control-'):
            arr.append(d)
            for r in d.get('arms',d.get('rows',[])):
                key=r.get('key')
                a=simple(r);a['job']=k
                if 'stage'not in a:a['stage']=hit['arguments'][0]
                if lane in ('p2','p3'):
                    a.update(eligible=d.get('eligible'),fold=d['spec']['fold'],length=d['spec']['length'])
                rows.append(a)
    check(len({l[0]for l in ledger})==len(ledger),'unique')
    write(out/'ledger.json',dict(source=rev,units=['job','data_sha256','physical','registered'],ledger=ledger))
    write(out/'summary.json',summary)
    if rows:save_csv(out/'trials.csv',rows)
    paired={}
    if lane in ('s','s2'):
        a=[r for r in rows if r['stage']=='sensor']
        b=[r for r in rows if r['stage']=='check']
        ref=summary['gate']['selected']
        check(summary['gate']['identity'],'observer control')
        for speed in [.5,.9,1.2]:
            dev=[r for r in a if r['speed']==speed]
            paired[f'dev_{speed}']=pair(dev,ref,'prior'if lane=='s2'else 'mean')
            if b:paired[f'check_{speed}']=pair([r for r in b if r['speed']==speed and r['terrain']=='hard'],ref,'prior'if lane=='s2'else 'truth')
        if b:paired['check_strip']=pair([r for r in b if r['terrain']!='hard'],ref,'prior'if lane=='s2'else 'truth')
    if lane=='y':
        dev=[r for r in rows if r['parent']<16360];confirm=[r for r in rows if r['parent']>=16360]
        selected=summary['development']['selected']
        for k in range(1,8):paired[f'dev{k}']=pair(dev,k,0,'bits')
        if confirm:
            paired['check']=pair(confirm,selected,0,'bits')
            for label in y.SPEC['worlds']:paired[label]=pair([r for r in confirm if r['scene']==label],selected,0,'bits')
    if lane=='x':
        for stage,compare in [('factor',[('b7','b0'),('b7','b4'),('b7','b5'),('b7','b6'),('aged','b7'),('imu','b7'),('held','b7')]),
                              ('transfer',[('Y_S2','M_S2'),('Y_truth','M_truth'),('Y_S2','Y_truth'),('M_S2','M_truth')]),
                              ('long',[('Y_S2','M_S2')])]:
            r=[a for a in rows if a['stage']==stage]
            for u,v in compare:paired[f'{stage}_{u}-{v}']=pair(r,u,v)
            if stage=='transfer':
                for f in y.SPEC['worlds']:paired[f]=pair([a for a in r if a['scene']==f],'Y_S2','M_S2')
    if lane in ('p2','p3'):
        good=[r for r in arr if r.get('eligible')]
        stat=[];fresh=0;borrowed=0
        for session in arr:
            if not session.get('rows'):continue
            i=session['spec']['parent']
            k=module.job(i);file=root/k/'table.npz';check(sha(file)==session['table'],'immutable table')
            with np.load(file) as table:
                u=table['utilities']
                check(np.array_equal(u,np.array([a['utility'] for a in session['rows']]).reshape(4,3,6)),'table scoring')
                v=table['features'];eq=bool(np.array_equal(v[:,:,:,:4],np.broadcast_to(v[0,0,0,:4],v[:,:,:,:4].shape)))
                check(eq==session['old_equal'],'old mask')
            fields=session.get('fields',[])
            for j in range(4):
                r=session['rows'][j*18]
                stat.append(dict(parent=i,field=j,event=r['event'],impact=r['patch_tick'],decision=r['decision'],
                    measured_lag_ms=(r['event']-r['patch_tick'])*2,verified=session['eligible'],
                    previous=fields[j]['old_event'] if fields else None,reused=fields[j]['reuse']if fields else None))
            fresh+=session['physical'];borrowed+=session.get('reused',0)
        save_csv(out/'clock.csv',stat)
        if good:
            u=np.array([[r['utility']for r in z['rows']]for z in good]).reshape(-1,4,3,6)
            f,b,d=p.oracle(u)
            paired=dict(absolute_gap=[difference(d[:,j])for j in range(3)],eligible=len(good),physical=fresh,reused=borrowed)
    if lane=='x2':
        for phase,flag,label in [('check',False,'new'),('check',True,'pressure'),('long',False,'long')]:
            subset=[a for a in rows if a['stage']==phase and a['pressure']==flag]
            variants=sorted({a['variant'] for a in subset})
            check(set(variants)==set(['base','Y5','mid']+(['search']if label!='long'else [])),'X2 variants')
            for j,u in enumerate(variants):
                for v in variants[:j]:paired[f'{label}_{u}-{v}']=pair(subset,u,v)
    if lane=='x3':
        check(summary['replicated']==24 and len(rows)==296,'X3 replicas')
        for label in ['check','pressure','long']:
            paired[label]={k:v for k,v in summary[label].items() if k.startswith('shear_')}
    if lane=='q2':
        table=[]
        for k,d in sorted(summary['conditions'].items()):
            for key,v in sorted(d['models'].items()):
                g=[a[key]for a in d['gradient']if key in a]
                table.append(dict(labels_per_six=k,method=key,mean_success_per_160=round(160*v['success'],4),
                    mean_utility=v['utility'],mean_regret=v['macro_regret'],
                    gradient_mse=float(np.mean([t['gradient_mse']for t in g]))if g else None,
                    cosine=float(np.mean([t['cosine']for t in g]))if g else None))
        save_csv(out/'labels.csv',table)
    if lane=='z'and rows:
        clocks=[]
        for a in arr:
            for r in a['arms']:
                if not r.get('contrasts'):continue
                for tag,cmp in r['contrasts'].items():
                    clocks.append(dict(parent=r['parent'],field=r['field'],left=r['name'],right=tag,**cmp))
        save_csv(out/'first_change.csv',clocks)
    if paired:write(out/'paired.json',paired)
    print(lane,'tasks',len(ledger),'physical',sum(a[2]for a in ledger),'rows',len(rows),'paired comparisons',len(paired))
if __name__=='__main__':
    for arg in sys.argv[1:]:export(*arg.split('=',1))
