"""From the checkout root: python -B scripts/p07cause/brake_verify.py."""
from pathlib import Path
import numpy as np,csv,json,collections,gzip
p=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/cause/brake'
def load(f):return list(csv.DictReader((p/f).open(encoding='utf8')))
q=load('cases.csv');t=load('touch.csv');w=load('windows.csv')
def v(rows,k):return np.array([float(x[k]) for x in rows])
def med(x):return round(float(np.median(x)),6)
def cmp(rows,k):
 y=v(rows,k);z=v(rows,'ref_'+k);return med(y),med(z),int(sum(y>z))
ss={x['id']:x for x in load('../../review/stops.csv')}
assert len(q)==len(ss)==len(set(x['id']for x in q))==221
for x in q:
 old=ss[x['id']]
 assert x['mode']==old['mode'] and abs(float(x['peak_ms'])-float(old['peak_ms']))<1e-6
 assert old['command_sha']==x['input_sha256'] and old['pass_seeds']==x['control_seeds']
 assert old['recording_sha']==x['native_sha256'] and abs(float(old['peak_speed'])-float(x['root_peak']))<1e-6
 assert abs(sum(float(x[k])for k in ('com_proj','rot_proj','leg_proj'))-float(x['root_peak']))<1.e-6
assert len(w)==221*13 and len(t)==2262
cc=load('contact-comparison.csv')
assert len(cc)==1133 and sum(int(x['n_refs'])for x in q)==912
assert sum(v(q,'com_over'))==166 and (v(q,'sat_channels')==0).all()
with gzip.open(p/'joints.csv.gz','rt') as f:
 records=collections.Counter()
 for r in csv.DictReader(f):
  assert len(r)==99 and abs(float(r['state_ms'])-float(r['force_ms'])-.2)<1.e-6
  records[r['id']]+=1
assert len(records)==895 and sum(records.values())==27025

for mode in ['late_first_low','over_at_200_after_low','rebound_after_200','pooled','comgood']:
 g=[x for x in q if x['mode']==mode or mode=='pooled' or (mode=='comgood'and x['com_over']=='0')]
 a=[r for r in cc if r['id']in set(x['id']for x in g)]
 b=[r for r in a if r['side']=='failure']; c=[r for r in a if r['side']=='reference']
 print(mode,len(g),'contacts',*[sum(bool(r['offset_ms']) and abs(float(r['offset_ms']))<=6 for r in gg) for gg in [b,c]],len(c),'before first',sum(float(r['contact_ms'])>float(r['first_bad_ms'])for r in g),'com speed drop after20',med(v(b,'com_change20')),sum(v(b,'com_change20')<0),'com90',sum(v(g,'peak_body_without_rot')<=.05))
 print('impulse higher',sum(abs(v(g,'impulse_y'))>v(g,'ref_abs_impulse_y')),'mom agree',sum(np.sign(v(g,'impulse_y'))==np.sign(v(g,'lever_Ns'))),'projection',med(v(g,'com_proj')),med(v(g,'rot_proj')),med(v(g,'leg_proj')))
for key in ['7911-now-94','7915-now-95']:
 print([r for r in t if r['id']==key and 125<float(r['force_time_ms'])<235])
g=[x for x in q if x['mode']=='late_first_low']
for start in [-200,-100,0]:
 k=[x for x in w if x['mode']=='late_first_low' and int(x['begin_ms'])==start and int(x['end_ms'])==start+100]
 print(start,{n:cmp(k,n)for n in ['abd_abs_norm_action','abd_abs_tau_Nm','hip_abs_tau_Nm','knee_abs_tau_Nm','abs_roll_deg','com_height_mm','abs_load_y_mm']})
