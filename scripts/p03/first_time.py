"""Fixed actuator input through the first 100 steps. Compare observer on/off and reset repeats."""
import numpy as np, torch
from p03.factor_eval import *
from p03.cmd_bandwidth import Recorder
BW=ROOT.parent/'MCP-RL-p03-549f1cb3644f/work/p03/P03-dev-E09-bandwidth-7321-128'
OLD=TRAIN/'work/p03/P03-dev-E09eval-track-7321-128'
def main():
    torch.set_num_threads(1)
    cfg=check_job('track',7321)
    labels=['original','instrumented']
    samples={}
    for name,path in zip(labels,[OLD,BW]):
        with np.load(path/'commands.npz') as z:
            samples[name]={k:z[k][0] if k in ('pose','vel','ctrl','down_N') else z[k] for k in ('pose','vel','q0','v0','ctrl','down_N')}
    inputs=samples['original']
    check(all(np.array_equal(inputs[k],samples['instrumented'][k]) for k in ('q0','v0','ctrl','down_N')),'first input mismatch')
    check(sha(OLD/'commands.npz')==read(BW/'summary.json')['source_commands'] and
        sha(BW/'commands.npz')==read(BW/'summary.json')['files']['commands.npz'],'source')
    sim=Plant(384,cfg)
    record=Recorder(sim)
    T=lambda x:torch.as_tensor(x,device='cuda')
    states=[];off=[]
    for i in range(12):
        observe=(i%4 in (1,2))
        sim.reset(torch.ones(384,dtype=torch.bool,device='cuda'))
        sim.q.copy_(T(inputs['q0']))
        sim.v.copy_(T(inputs['v0']))
        sim.u.copy_(T(inputs['ctrl']))
        sim.wrench[:,sim.body,2]=-T(inputs['down_N'])
        sim.warning.zero_()
        check(torch.equal(sim.u,T(inputs['ctrl'])) and torch.equal(sim.q,T(inputs['q0'])) and torch.equal(sim.v,T(inputs['v0'])),'reset')
        for _ in range(10):(record if observe else sim.wp).capture_launch(sim.graph)
        sim.wp.synchronize()
        states.append((f'repeat{i}',sim.q.cpu().numpy().copy(),sim.v.cpu().numpy().copy()))
        off.append(not observe)
    doc=[]
    for name,z in samples.items():
        states.append((name,z['pose'],z['vel']))
    for i,(a,q,v) in enumerate(states):
        for j,(b,p,w) in enumerate(states[:i]):
            doc.append(dict(left=a,right=b,max_q=float(np.max(np.abs(q-p))),max_v=float(np.max(np.abs(v-w))),
                median_v=float(np.median(np.abs(v-w))),different_worlds=int(np.sum(np.any(v!=w,axis=1)))))
    out=OUT/job('E09-reset-7321-128')
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'samples.npz',q=np.asarray([x[1] for x in states]),v=np.asarray([x[2] for x in states]),off=off)
    same_off=[a for a in doc if a['left'] in ['repeat'+str(i) for i in range(12) if off[i]] and a['right'] in ['repeat'+str(i) for i in range(12) if off[i]]]
    save(out/'summary.json',dict(id=out.name,prior=[sha(p/'commands.npz') for p in (OLD,BW)],ok=True,passed=False,source=REV,
        simulated_steps=384*100*12,updates=0,observation_off=off,differences=doc,raw=sha(out/'samples.npz'),
        equal_off=sum(d['different_worlds']==0 for d in same_off),pairs=len(same_off),max_off=max(d['max_v'] for d in same_off),
        scope='ABA repeated identical q/v reset and first actuator vectors. A single simulated decision. Variability at identical input is not evidence of a specific solver defect.'))
if __name__=='__main__':main()
