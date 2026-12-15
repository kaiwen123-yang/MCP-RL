"""Export auditable matched-policy comparisons and check perturbation sizes."""
from policy_compare import *

def summary(x):
    v=np.asarray(x)
    return dict(med=float(np.median(v)),q25=float(np.percentile(v,25)),q75=float(np.percentile(v,75)),pos=int((v>0).sum()),neg=int((v<0).sum()),n=int(v.size))
def export():
    nowrite()
    result={}
    nets=[model(s)[0]for s in SEEDS]
    events=[]
    actor_rows=[]
    probes=list(csv.DictReader(open(OUT/'probe.csv')))
    allrows=list(csv.DictReader(open(OUT/'contrast.csv')))
    for kind in ('fall','stop'):
        f=np.load(OUT/f'stats-{kind}.npz')
        meta=json.loads(f['meta'].item());sigs=f['signals'];edges=(f['edges']*20).tolist();labs=f['labels'].tolist()
        table={}
        for k,label in enumerate(labs):
            if label not in ('z_diff','front_z','rear_z','pitch_sens','roll_sens','hist_delta','phase_delta','cmd_delta','gyro_delta','ctrl_step','pitch_xresponse','pitch_zresponse','history_gain'):continue
            for l,(a,b) in enumerate(zip(edges,edges[1:])):
                ff,sf,fs,ss,rd=sigs[:,:,l,k].T
                table[f'{label}_{a}']=dict(ms=[a,b],fail=summary(ff),pass_actor=summary(sf),paired=summary(ff-sf),on_successful=summary(rd))
        result[kind]=table
        attrs=([('z_diff',-200),('z_diff',0),('pitch_sens',0),('roll_sens',0),('pitch_xresponse',0),('hist_delta',0),('phase_delta',0),('pitch_sens',1200),('roll_sens',1200),('hist_delta',1200)] if kind=='fall' else
               [('cmd_delta',0),('hist_delta',0),('phase_delta',0),('phase_delta',20),('phase_delta',60),('phase_delta',100),('phase_delta',200)])
        ctr={r['id']:r for r in allrows if r['kind']==kind}
        evidence=[]
        for i,r in enumerate(meta):
            row=dict(id=r['id'],panel=r['panel'],world=r['world'],seed=r['seed'],pass_seeds=r['pass_seeds'],matched_hash=r['cmd_sha'])
            for attr,t in attrs:
                x=sigs[i,:,edges.index(t),labs.index(attr)]
                for suffix,y in zip(('F','S','D','rev'),(x[0],x[1],x[0]-x[1],x[4])):
                    row[f'{attr}_{t}_{suffix}']=round(float(y),8)
            others=[v for v in ctr.values() if int(v['world'])==r['world'] and int(v['seed'])==r['seed'] and int(v['strict_pass'])]
            attr='lasthold_dz' if kind=='fall' else 'stop0_phase'
            row['same_seed_other_panels']=' '.join(x['panel']for x in others)
            row['other_panel_gap']=round(float(ctr[r['id']][attr])-float(np.median([float(x[attr])for x in others])),7) if others else ''
            evidence.append(row)
        writecsv('policy-'+kind+'.csv',evidence)
        z=[x for x in probes if x['id'] in {r['id']for r in meta} and x['window'] in ('lasthold','release','stop0','stop1')]
        actor_rows.extend(z)
        # Recompute sensitivity with three gyro perturbation scales.
        if kind=='fall':
            band={}
            for panel in PANELS:
                logs=[dict(np.load(OUT/f'in-{s}-{panel}.npz'))for s in SEEDS]
                sub=[r for r in meta if r['panel']==panel]
                for offset in [0,60]:
                    x=[];bias=[]
                    for r in sub:
                        i=SEEDS.index(r['seed']);w=int(np.searchsorted(K0,r['world']))
                        a=r['origin']+offset
                        x.append(logs[i]['obs'][a:a+10,w]);bias.append(logs[i]['bias'][a:a+10,w])
                    x=np.asarray(x);b=np.asarray(bias);neutral=logs[0]['q0'][0,7:]
                    for step in (.1,.2,.4):
                        for ch in (24,25):
                            xp=x.copy();xm=x.copy()
                            xp[...,ch]+=step;xm[...,ch]-=step
                            mags=[]
                            for m in nets:
                                up=target(forward(m,xp),neutral,b)
                                um=target(forward(m,xm),neutral,b)
                                mags.append(avg(l2(up-um))/2)
                            mags=np.array(mags)
                            key=f'{offset*20}_{ch}_{step}'
                            vals=band.setdefault(key,[])
                            for i,r in enumerate(sub):
                                fail=float(mags[SEEDS.index(r['seed']),i])
                                ok=float(np.median([mags[SEEDS.index(int(t)),i]for t in r['pass_seeds'].split()]))
                                vals.append(fail-ok)
            result['gyro_probe']={k:summary(v)for k,v in band.items()}
    writecsv('same-input-six.csv',actor_rows)
    (OUT/'signals.json').write_text(json.dumps(result,indent=1,sort_keys=True)+'\n')
    print({k:[v['pos'],v['neg']] for k,v in result['gyro_probe'].items()})
    print('raw rows',len(actor_rows))

if __name__=='__main__':export()
