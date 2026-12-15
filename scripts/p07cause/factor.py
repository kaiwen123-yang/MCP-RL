"""P07 paired target/control comparison. PC invocation, remote reads only compact frozen scores."""
import csv
import io
import json
from pathlib import Path
import subprocess

P07=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07'
DEST=P07/'cause/factor'
ARMS=['predict','events','band','coupled']
EXTRA=['holdonly','swaponly','holdband','swapband']
REMOTE=r"""
from pathlib import Path
import hashlib,json,numpy as np
B=Path('/root/autodl-tmp')
REV='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
ROOT=B/('MCP-RL-p04-'+REV[:12])/'work/p04'
pool=B/'MCP-RL-w61-joint/work/w61/pool/jobs'
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out={}
for a in ('predict','events','band','coupled','holdonly','swaponly','holdband','swapband'):
 extra=a in ('holdonly','swaponly','holdband','swapband')
 if extra:
  REV='7ee742344082023f290fb9b3426e87810dff66ee'
  ROOT=B/('MCP-RL-p04-'+REV[:12])/'work/p04'
 for seed in range(7911,7914 if extra else 7917):
  run='P04-dev-S7-gait-'+a+'-'+str(seed)
  train=load(ROOT/run/'receipt.json')
  train_f=pool/(run+'.json')
  jt=load(train_f)
  assert jt['state']=='ended' and jt['exit_code']==0 and jt['job']==run and Path(jt['runtime'])==ROOT.parents[1]
  assert sha(train_f)==load(B/'P04-release-20261212-d57/complete'/train_f.name)['ticket_sha256']
  assert train['source']==REV and train['optimizer_steps']==16384 and train['update']==512 and train['training_complete']
  assert train['arm']==a and train['seed']==seed and train['id']==run and train['actor_delta']>0
  assert sha(ROOT/run/'update-000512.pt')==train['checkpoint']['sha256']
  assert (ROOT/(run+'.issued')).read_text().strip()==REV
  for v in ('now','lag30','straight'):
   k=f'P04-dev-S7-panel-{a}-{seed}-{v}'
   d=ROOT/k;t=pool/(k+'.json');ticket=load(t)
   assert ticket['state']=='ended' and ticket['exit_code']==0 and ticket['job']==k and Path(ticket['runtime'])==ROOT.parents[1]
   assert sha(t)==load(B/'P04-release-20261212-d57/complete'/t.name)['ticket_sha256']
   r=load(d/'receipt.json')
   assert (r['id'],r['source'],r['task'],r['panel'],r['arm'],r['seed'],r['primary'],r['ok'])==(k,REV,run,v,a,seed,'exchange_joint',True)
   assert (ROOT/(k+'.issued')).read_text().strip()==REV
   assert r['checkpoint']==train['checkpoint']['sha256'] and r['training_source']==REV
   start=load(d/'start.json')
   assert start['training_record']==sha(ROOT/run/'receipt.json') and start['training']==run and start['updates']==0
   assert start['initial_sha256']==train['initial_sha256'] and start['schedule_sha256']==train['schedule_sha256']
   for name in ['cases.npz','work500.npz','e11_signal_cases.npz']:
    assert sha(d/'score'/name)==r['files']['score/'+name]
   z=dict(np.load(d/'score/cases.npz'))
   with np.load(d/'score/work500.npz') as w:
    assert np.array_equal(w['ids'],z['world'])
    pre=z['before']&(w['progress_m'][:,0]>=.5*w['expected_m'][:,0])
   with np.load(d/'score/e11_signal_cases.npz') as e:
    assert np.array_equal(z['world'],e['world']) and np.array_equal(z['dense_settled'],e['dense_settled'])
    ever=e['ever_stop']
   fall=(z['reason']&1)!=0; late=fall&(z['first']>=z['restart']+75)
   swapped=z['post_switch_count']>0
   joint=z['directed_dense_joint']&swapped
   assert len(z['world'])==len(set(z['world']))==320
   assert set(z['world'])==set(range(64,384)) and r['stops']['n']==320
   assert np.array_equal(late,z['fall_late']) and np.array_equal(fall,z['fall']) and np.array_equal(joint,z['exchange_joint'])
   assert int(joint.sum())==r['stops']['exchange_joint'] and int(late.sum())==r['stops']['fall_late']
   assert not z['joint_limit'].any() and not z['nonfinite'].any()
   assert np.array_equal(~fall,z['full'])
   bits=[z['full'],fall,late,swapped,joint,pre,z['dense_settled'],z['settled'],ever,z['directed_dense_joint'],z['post_window_valid']]
   flags=sum(x.astype(np.int32)*(2**i)for i,x in enumerate(bits))
   out[k]=dict(source=REV,training_job=run,training_receipt=sha(ROOT/run/'receipt.json'),seed=seed,panel=v,arm=a,matrix=r['matrix'],checkpoint=r['checkpoint'],schedule=train['schedule_sha256'],initial=train['initial_sha256'],scores=r['files']['score/cases.npz'],world=z['world'].tolist(),start=z['stop'].tolist(),go=z['restart'].tolist(),first=z['first'].tolist(),groups=z['group'].tolist(),flags=flags.tolist())
print(json.dumps(out,separators=(',',':')))
"""
def read(f):
    with f.open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def save(name,rows):
    out=io.StringIO()
    wr=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    (DEST/name).write_text(out.getvalue(),encoding='utf8',newline='\n')

def collect():
    src="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; nice -n 15 ionice -c 3 taskset -c 31 /root/miniconda3/bin/python -B -"
    out=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','autodl-d57',src],input=REMOTE.encode()))
    stages={i['id']:i for i in read(P07/'rigid-stages.csv')}
    assert len(stages)==72 and len(out)==108 and set(stages)<set(out)
    targets={r['id']:r for name in ['falls','stops'] for r in read(P07/f'review/{name}.csv')}
    assert len(targets)==588
    m={};mats={};init={};meta=[]
    for k,z in sorted(out.items()):
        a=z['arm'];seed=z['seed'];panel=z['panel']
        assert z['matrix']==mats.setdefault(panel,z['matrix'])
        assert (z['initial'],z['schedule'])==init.setdefault(seed,(z['initial'],z['schedule']))
        if a in ARMS:
            assert z['checkpoint']==stages[k]['checkpoint'] and stages[k]['cases_sha256']==z['scores']
        else:
            assert a in EXTRA and seed<=7913
        meta.append(dict(job=k,**{n:z[n] for n in ('source','training_job','training_receipt','matrix','initial','schedule','checkpoint','scores')}))
        for w,start,go,f,flags,g in zip(z['world'],z['start'],z['go'],z['first'],z['flags'],z['groups']):
            key=f'{seed}-{panel}-{w}'
            common=dict(id=key,seed=seed,panel=panel,world=w,group=g,start_tick=start,release_tick=go,stop_ms=20*(go-start))
            row=m.setdefault(key,dict(**common))
            assert all(row[n]==common[n] for n in common)
            full,fall,late,swap,joint,pre,dense,sparse,ever,directed,post=[int((flags>>i)&1) for i in range(11)]
            assert full+fall==1
            side=dict(full=full,fall=fall,late=late,fall_ms=20*(f+1-go) if fall else '',swap=swap if post else '',joint=joint,
                prestop=pre if full else '',dense=dense if full else '',sparse=sparse if full else '',ever=ever if full else '',
                motion=directed if full else '',stop_fail=int(full and pre and not dense))
            row.update({a+'_'+n:v for n,v in side.items()})
    rows=[]
    for key,r in sorted(m.items()):
        assert all(a+'_fall' in r for a in ARMS)
        assert all((a+'_fall' in r)==(r['seed']<=7913)for a in EXTRA)
        x=targets.get(key,{})
        kind='fall' if r['coupled_late'] else 'stop' if r['coupled_stop_fail'] else ''
        assert kind==x.get('kind','')
        if x:
            assert x['matrix_sha']==mats[r['panel']] and x['group']==r['group']
            if kind=='fall':assert int(x['trigger_ms'])==r['coupled_fall_ms']
        r.update(target=kind,stop_mode=x.get('mode',''))
        rows.append(r)
    assert len(rows)==5760 and sum(bool(r['target'])for r in rows)==len(targets)
    assert len({a['checkpoint']for a in meta})==36
    assert len({a['training_job'] for a in meta})==36 and len({a['training_receipt'] for a in meta})==36
    assert len(mats)==3 and len(set(mats.values()))==3
    return rows,meta

def total(g,k):return sum(r[k]for r in g if r[k]!='')
def summary(rows):
    samples={}
    samples['all']=rows
    samples['combo']=[r for r in rows if r['group'].startswith('unseen_combo_')]
    samples['short']=[r for r in rows if r['group'].startswith('stop_short_')]
    samples['late367']=[r for r in rows if r['target']=='fall']
    samples['stop221']=[r for r in rows if r['target']=='stop']
    for name in ['all','combo','short','late367','stop221']:
        base=samples[name]
        for field in ['seed','group','panel']+(['stop_mode'] if name=='stop221' else []):
            for v in sorted(set(i[field]for i in base)):
                samples[f'{name}_{field}_{v}']=[r for r in base if r[field]==v]
    agg=[]
    for label,z in samples.items():
        extra = '_seed_' in label and label.endswith(('7911','7912','7913'))
        for a in ARMS+(EXTRA if extra else []):
            c=lambda k:total(z,a+'_'+k)
            agg.append(dict(subset=label,arm=a,n=len(z),full=c('full'),any_fall=c('fall'),late=c('late'),late_with_swap=sum(r[a+'_late']and r[a+'_swap']==1 for r in z),eligible_pre=c('prestop'),dense_stop_failed=c('stop_fail'),full_dense=c('dense'),full_dense_miss=c('full')-c('dense'),sparse_pass_dense_fail=sum(r[a+'_sparse']==1 and r[a+'_dense']==0 for r in z),swap=c('swap'),motion=c('motion'),joint=c('joint')))
    return samples,agg

def comparisons(samples):
    pairs=[];factor=[];counts=[]
    for group in ('all','combo','short','late367','stop221'):
        for seed in [None,*range(7911,7917)]:
            cohort=[r for r in samples[group] if seed is None or r['seed']==seed]
            if not cohort:continue
            # Descriptive contrasts of unconditional rates. No independent-case inference.
            for field in ['fall','late','stop_fail','joint']:
                p,e,b,c=[total(cohort,a+'_'+field)for a in ARMS]
                n=len(cohort)
                factor.append(dict(subset=group,seed=seed or 'all',endpoint=field,n=n,predict=p,events=e,band=b,coupled=c,
                   reward_no_smooth=e-p,reward_smooth=c-b,smooth_no_reward=b-p,smooth_reward=c-e,
                   interaction_count=c-b-e+p,interaction_pp=round(100*(c-b-e+p)/n,5)))
            for arm in ARMS[:-1]:
                def risk(r):
                    return all(r[k+'_full']or r[k+'_late'] for k in [arm,'coupled'])
                for field,name,eligible in [('fall','all',lambda r:True),('late','both_survive_1p5',risk),
                    ('late','both_survive_1p5_and_swap',lambda r:risk(r)and r[arm+'_swap']==r['coupled_swap']==1),
                    ('stop_fail','both_full_pre',lambda r:r[arm+'_prestop']==r['coupled_prestop']==1),('joint','all',lambda r:True)]:
                    valid=[r for r in cohort if eligible(r)]
                    table=[sum((r[arm+'_'+field],r['coupled_'+field])==(x,y)for r in valid)for x in range(2)for y in range(2)]
                    assert sum(table)==len(valid)
                    pairs.append(dict(subset=group,seed=seed or 'all',alternative=arm,endpoint=field,requires=name,n=len(valid),
                                      neither=table[0],coupled_only=table[1],alternative_only=table[2],both=table[3],
                                      alternative_yes=table[2]+table[3],coupled_yes=table[1]+table[3]))
            for field in ['late','fall','joint','dense','stop_fail']:
                g=[r for r in cohort if any(r[arm+'_'+field]==1 for arm in ARMS[:-1])]
                counts.append(dict(subset=group,seed=seed or 'all',alternative_endpoint=field,n=len(cohort),any_other=len(g),
                                   none_other=len(cohort)-len(g),unique_seed_world=len(set((r['seed'],r['world']) for r in g))))
    save('contrasts.csv',factor)
    save('paired_transitions.csv',pairs)
    save('any_alternative.csv',counts)

def make_arm_summary(rows):
    # Each group contains all matched observations; blank percentages mean an empty risk set.
    names=['predict','holdonly','swaponly','events','band','holdband','swapband','coupled']
    out=[]
    for cohort,nums,arms in [('main6',range(7911,7917),ARMS),('matched3',range(7911,7914),names)]:
        for seed in [None,*nums]:
            for kind in ['all','combo','short','long','bias','load']:
                for panel in ['all','now','lag30','straight']:
                    part=[r for r in rows if r['seed']in nums and (seed is None or r['seed']==seed)
                        and (panel=='all' or panel==r['panel'])
                        and (kind=='all' or r['group'].rsplit('_',1)[0]=={'combo':'unseen_combo','short':'stop_short','long':'stop_long'}.get(kind,kind))]
                    n=len(part)
                    assert n==(len(nums)if seed is None else 1)*(3 if panel=='all'else 1)*(320 if kind=='all' else 64)
                    for arm in arms:
                        assert all(arm+'_fall' in r for r in part)
                        def cnt(key):return total(part,arm+'_'+key)
                        pre=cnt('prestop')
                        full=cnt('full')
                        miss=cnt('stop_fail')
                        reached=pre-miss
                        motion=cnt('motion')
                        joint=cnt('joint')
                        assert 0<=joint<=motion<=reached<=pre<=full<=n
                        assert full+cnt('fall')==n
                        out.append(dict(cohort=cohort,seed=seed or 'all',panel=panel,condition=kind,arm=arm,
                            smooth=int(arm in ['band','holdband','swapband','coupled']),
                            hold=int(arm in ['holdonly','events','holdband','coupled']),
                            swap_reward=int(arm in ['swaponly','events','swapband','coupled']),n=n,
                            any_fall=cnt('fall'),late=cnt('late'),
                            late_with_swap=sum(r[arm+'_late']and r[arm+'_swap']==1 for r in part),
                            full=full,pre_failed_after_full=full-pre,stop_ineligible=n-pre,eligible_pre=pre,
                            stop_pass=reached,stop_fail=miss,stop_fail_pct_eligible=round(100*miss/pre,4) if pre else '',
                            recovery_failed=reached-motion,motion=motion,only_exchange_missing=motion-joint,
                            first_second_swap=cnt('swap'),swap_window_observed=sum(r[arm+'_swap']!='' for r in part),
                            joint=joint,joint_pct=round(100*joint/n,4)))
    save('arm_summary.csv',out)
    print('cohort condition arm n fall late eligible_pre stop_pass stop_fail motion joint joint_pct')
    for r in out:
        if r['panel']=='all' and r['seed']=='all' and r['condition']in ('all','short','combo'):
            print(r['cohort'],r['condition'],r['arm'],*[r[k]for k in ('n','any_fall','late','eligible_pre','stop_pass','stop_fail','motion','joint','joint_pct')])


def matched3_edges(samples):
    # Compare a one-bit change on the same three seeds, by condition and seed.
    edges=[]
    for factor,pairs in {
        'hold':[('predict','holdonly'),('swaponly','events'),('band','holdband'),('swapband','coupled')],
        'swap_reward':[('predict','swaponly'),('holdonly','events'),('band','swapband'),('holdband','coupled')],
        'smooth':[('predict','band'),('holdonly','holdband'),('swaponly','swapband'),('events','coupled')],
    }.items():
        for off,on in pairs:
            for subset in ('all','combo','short'):
                for seed in (None,7911,7912,7913):
                    base=[r for r in samples[subset] if r['seed']<7914 and (seed is None or r['seed']==seed)]
                    for endpoint in ('joint','fall','late','stop_fail'):
                        eligible=[r for r in base if endpoint!='stop_fail' or r[off+'_prestop']==r[on+'_prestop']==1]
                        tab=[sum((r[off+'_'+endpoint],r[on+'_'+endpoint])==(x,y) for r in eligible)
                             for x in (0,1) for y in (0,1)]
                        n=len(eligible)
                        assert sum(tab)==n
                        edges.append(dict(condition=subset,seed=seed or 'all',changed=factor,arm_off=off,arm_on=on,
                            endpoint=endpoint,registered=len(base),paired_eligible=n,excluded=len(base)-n,
                            neither=tab[0]if n else '',only_on=tab[1]if n else '',only_off=tab[2]if n else '',
                            both=tab[3]if n else '',delta_count=tab[1]-tab[2]if n else '',
                            delta_pp=round(100*(tab[1]-tab[2])/n,5)if n else ''))
    save('matched3_edges.csv',edges)

def main():
    rows,meta=collect()
    rows.sort(key=lambda r:(r['seed'],r['panel'],r['world']))
    DEST.mkdir(parents=True,exist_ok=True)
    samples,agg=summary(rows)
    comparisons(samples)
    save('panel_sources.csv',meta)
    save('matched.csv',rows)
    save('strata.csv',agg)
    make_arm_summary(rows)
    matched3_edges(samples)

if __name__=='__main__':main()
