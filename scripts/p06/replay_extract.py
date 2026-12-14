"""Pull selected trajectories, no state progression. On the PC pass a private working directory."""
from pathlib import Path
import csv,sys,subprocess,json
from night_native import cmd,dst
runs=list(csv.DictReader((dst/'native.csv').open(encoding='utf8')))
sources={}
cases={'05':[('M','lf'),('A','base'),('A','early_fixed'),('A','early')],
       '49':[('A','base'),('A','fixed'),('A','early_fixed'),('A','early')],
       'new':[('A','early_fixed'),('A','early')]*2}
for label,arms in cases.items():
    for j,(phase,arm) in enumerate(arms):
        i=(93 if j<2 else 96) if label=='new' else int(label)
        card='hidden_hold' if i==49 else 'short_brake'
        row,=[r for r in runs if r['phase']==phase and r['arm']==arm and int(r['parent'])==i and r['card']==card]
        sources[label+str(j)]=(row['source'],row['sha256'])
src=r'''
import numpy as np,io,json,sys,hashlib
from pathlib import Path as P
root=P('/root/autodl-tmp')
sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
data={}
for name,(path,expected) in sources.items():
    f=root/path
    r=json.loads((f/'result.json').read_bytes())
    assert sha(f/'result.json')==expected and sha(f/'signals.npz')==r['clock_sha256']
    with np.load(f/'trajectory.npz')as z:x=z['control']
    with np.load(f/'signals.npz')as z:y=z['raw_fz']
    assert len(x)==(len(y)+9)//10
    raw=np.pad(y,((0,len(x)*10-len(y)),(0,0))).reshape(len(x),10,4)
    count=r['window'][1]-r['window'][0]
    data[name]=np.c_[x[:,1:20],x[:,20:23],raw.max(axis=1)]
    data[name+'times']=np.array([0,count])
base=root/'MCP-RL-p04-eff2a6beb48d/work/p04'
arms=['base','exchange','predict','both']
dirs=[base/('P04-dev-S6-rescore-'+arm+'-7814-now') for arm in arms]
props=['world','stop','restart','group','full','dense_settled','post_switch_count','exchange_joint']
tests=[{k:z[k]for k in props}for p in dirs for z in [np.load(p/'score/cases.npz')]]
t=tests[0]
mask=((t['group']=='stop_long_left')&t['dense_settled']&(t['post_switch_count']==0)&tests[2]['exchange_joint']&
      (~tests[1]['dense_settled'])&(~tests[3]['dense_settled'])&(tests[1]['post_switch_count']>0)&(tests[3]['post_switch_count']>0))
i=int(np.flatnonzero(mask)[0])
w=int(t['world'][i]);data['gait_id']=w
for j,p in enumerate(dirs):
    tag='walk'+str(j);z=tests[j]
    assert z['world'][i]==w and z['full'][i] and t['restart'][i]==z['restart'][i]
    with np.load(p/'original/native500.npz')as a:
        data[tag]=np.c_[a['qpos'][:,w],a['qvel'][:,w,:3],a['fz'][:,w]]
    data[tag+'times']=np.array([t['stop'][i]*10,t['restart'][i]*10])
    data[tag+'outcome']=np.array([z[k][i]for k in props[-3:]])
# One last-night fall, paired across the three timing variants. No post-failure states.
turns=[(324,'turn','rescore','original',('exchange-7816-now','exchange-7816-lag30','exchange-7816-straight','base-7816-now')),
       (333,'direct','finish','recordings',('predict-7813-straight','predict-7813-now','predict-7813-lag30','base-7813-straight'))]
for w,mode,line,recording,variants in turns:
  for j,variant in enumerate(variants):
    tag=mode+str(j)
    folder=base/('P04-dev-S6-'+line+'-'+variant)
    with np.load(folder/'score/cases.npz')as a:
        h=int(np.flatnonzero(a['world']==w)[0])
        assert (a['reason'][h]==1)==(j==0)
        limit=min(600,int(a['first'][h])+1)*10
        b=int(a['restart'][h])*10
        data[tag+'times']=np.array([int(a['stop'][h])*10,b])
        changes=int(a['post_switch_count'][h])
    with np.load(folder/recording/'native500.npz')as a:
        values=np.c_[a['qpos'][:limit,w],a['qvel'][:limit,w,:3],a['fz'][:limit,w]]
        data[tag]=values
        data[tag+'outcome']=np.array([int(np.linalg.norm(values[b-101:b,19:21],axis=1).max()<=.05),changes,0])
buffer=io.BytesIO()
np.savez_compressed(buffer,**data)
sys.stdout.buffer.write(buffer.getvalue())
'''
if __name__=='__main__':
    out=Path(sys.argv[1])
    raw=subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=('sources='+repr(sources)+'\n'+src).encode())
    assert raw.startswith(b'PK')
    (out/'clips.npz').write_bytes(raw)
    (out/'sources.json').write_text(json.dumps(sources,indent=2))
    print(len(raw))
