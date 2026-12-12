"""Frozen E07 prediction on new parents. Never read F07 branch data here."""
import os,sys,time,subprocess as sp
import numpy as np
import torch
from torch import nn
from pathlib import Path
from p03.e07_data import B,F03,sensors,LAGS,sha,read,put,head,FLAGS
from p03.e07_train import ARMS
from p03.e07_score import RUN
ROOT=B/'MCP-RL-p03-c1c33731894c/work/p03/F07'
BASE=Path('work/p03')
SEALED=B/'MCP-RL-p03-c1c33731894c/work/p03/P03-dev-E07-score-r1/transfer.json'
VIEWS=['full','no_load','encoder_history','no_action']
MOVES=['quick','protect','lateral']
PROTOCOL=dict(arms=VIEWS,primary='full',timing='input at T0-2ms or earlier plus each of three proposals',
    selection='minimum equal-mean time over 4 held folds x 3 seeds; within 2 ms prioritize quick, protect, lateral; also exact',
    eligible='all 3 proposals in both free and external500. No schedule flag reaches the network.',
    controls={'fixed_quick':[0,0],'fixed_protect':[1,1],'fixed_lateral':[2,2],
              'announced_protect':[0,1],'announced_lateral':[0,2]},
    score='2.4s original native cost regret by schedule. Tie 0.001. Require three valid per menu, report missing and failures.',
    audit='Check first command difference, parent digest and seal time versus earliest native result and branch start.')
def prefix(p):
    hp=p/'parent.json';tr=p/'approach/trajectory.npz'
    stamp=read(hp)['stamp']
    a=np.load(tr)['control']
    assert np.array_equal(np.rint(a[:,0]*500),np.arange(stamp['ticks']-len(a),stamp['ticks']))
    v=sensors(*[a[:,i:j] for i,j in ((8,20),(26,38),(38,50),(23,26))])
    d={k:arr[-LAGS] for k,arr in v.items()}
    assert stamp['active_pair'] in ([0,3],[1,2])
    z=dict(now=d['enc'][0],history=d['enc'][1:],motion=d['pose'],command=d['policy'],load=d['proxy'])
    X={}
    for name in VIEWS:
        parts=[np.array([stamp['active_pair'][0],0.],dtype='f')]
        for key,w in z.items():parts.append((w if key in ARMS[name] else np.zeros_like(w)).ravel())
        X[name]=torch.from_numpy(np.concatenate(parts))
    return X,dict(parent=sha(hp),trajectory=sha(tr),last_input_tick=stamp['ticks']-1,issue_tick=stamp['ticks'])
def run(i):
    torch.set_num_threads(1)
    key=f'P03-dev-E07-blind-{i}';out=BASE/key;out.mkdir(exist_ok=False,parents=True)
    f=RUN/'fits.json'
    assert sha(f)=='6d2681620cb578a567fb4003105dbacefdd8ffad1898e2a4c7f2e180fddec371'
    old=read(SEALED)
    X,meta=prefix(ROOT/f'parent-{i}')
    x0,_=prefix(F03/'parent-0')
    forecasts={};proof={}
    with torch.no_grad():
        for name in VIEWS:
            inputs=torch.stack([x0[name],X[name]])
            actions=torch.eye(3) if 'candidate' in ARMS[name] else torch.zeros(3,3)
            net=nn.Sequential(nn.Linear(inputs.shape[1]+3,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,3))
            arr=[]
            for r in read(f):
                if r['arm']!=name:continue
                path=RUN/r['checkpoint'];assert sha(path)==r['weight_sha']
                state=torch.load(path,weights_only=True,map_location='cpu')
                net.load_state_dict(state['weights'])
                x=((inputs-state['mu'])/state['sd'].clamp_min(.0001)).clamp(-8,8)
                y=net(torch.cat([x.repeat_interleave(3,dim=0),actions.repeat(2,1)],1)).reshape(2,3,3)
                arr.append(torch.cat([y[:,:,:2].sigmoid(),350+80*y[:,:,2:]],2).numpy())
            assert len(arr)==12
            means=np.mean(arr,0,dtype='d')
            err=float(np.max(abs(means[0,:,2]-old[name][0]['predicted'])))
            assert err<.005
            proof[name]=err
            qq=means[1]
            preds=qq[:,2]
            forecasts[name]=dict(values=qq.tolist(),exact=int(preds.argmin()),
                priority=int(np.flatnonzero(preds<=preds.min()+2)[0]))
    row=dict(id=key,source=head(),parent_index=i,models_sha=sha(f),prior_check_ms=proof,
         issued_before_readout=True,sealed_unix=time.time(),prefix=meta,moves=MOVES,
         fields=['p350','p400','time_ms'],forecasts=forecasts,new_physics=0,new_updates=0,
         protocol=PROTOCOL,primary='full',fixed_choice=0,tie_ms=2.,priority=MOVES,passed=False,
         scope='Replay from a causal prefix; pre-outcome timing requires independent receipt check.',**FLAGS)
    put(out/'summary.json',row)
    print(sha(out/'summary.json'),forecasts['full'])
def schedule():
    pending=list(range(4)); jobs={}
    while pending or jobs:
        for i in pending.copy():
            key=f'P03-dev-E07-blind-{i}'
            ticket=B/'MCP-RL-w61-joint/work/w61/pool/jobs'/('P03-dev-F07-'+str(i)+'.json')
            if (ROOT/f'parent-{i}/parent.json').is_file():
                jobs[i]=sp.Popen(['bash','scripts/p03/launch.sh',key,'1','2','0','1','p03.e07_blind',str(i)])
                pending.remove(i)
            elif read(ticket)['state']=='ended':
                print('missing parent',i);pending.remove(i)
        for i,p in list(jobs.items()):
            if p.poll() is not None:print('closed',i,p.returncode,flush=True);del jobs[i]
        if pending or jobs:time.sleep(3)
if __name__=='__main__':
    assert os.getenv('CODEX_HOOK')=='0'
    if len(sys.argv)==1:schedule()
    else:
        assert os.getenv('W61_SLOTS')
        run(int(sys.argv[1]))
