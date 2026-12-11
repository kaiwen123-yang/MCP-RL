"""PPO baseline on the batched Go2. No actor update before the registered R1 certificate."""
import sys, json, os
from .resident import DATA,read,head
from .storage import check

def train(mode):
    gate=read(DATA/'L6_R1.json')
    check(gate['passed'] and gate['calibrated'] and gate['rigid_matched'],'R1')
    if mode=='soil':check(read(DATA/'L6_ppo_rigid.json')['passed'],'rigid baseline')
    import torch
    from torch import nn
    from torch.distributions import Normal
    from .gpu import make,inputs,wp,mw
    torch.manual_seed(6201)
    n=256; horizon=32
    initial,u=inputs()
    m,model,d,feet,h,prev,reaction,reset=make(n,initial,4 if mode=='soil' else 0)
    check(mode=='rigid' or getattr(model,'p02_calibration_sha256',None)==gate.get('calibration_sha256','missing'),
          'transfer requires the R1 material implementation')
    target=torch.as_tensor(u[0],device='cuda')
    lo,hi=torch.tensor(m.actuator_ctrlrange.T,device='cuda',dtype=torch.float32)
    q,v=wp.to_torch(d.qpos),wp.to_torch(d.qvel);act=wp.to_torch(d.ctrl)
    net=lambda out:nn.Sequential(nn.Linear(35,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,out)).cuda()
    actor=net(12);critic=net(1)
    if mode=='soil':
        old=torch.load(DATA/'artifacts/L6_ppo_rigid/actor.pt',map_location='cuda',weights_only=True)
        actor.load_state_dict(old['actor'])
    opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=3.e-4)
    history=[]
    def observe():return torch.cat((q[:,2:],v),1).clone()
    def value(x):return critic(x).squeeze(-1)
    def dist(s):return Normal(actor(s),.3)
    def tick():
        for _ in range(10):mw.step(model,d)
    tick();wp.synchronize()
    with wp.ScopedCapture() as cap:tick()
    for epoch in range(8):
        reset(); roll=[]
        with torch.no_grad():
            for j in range(horizon):
                obs=observe(); policy=dist(obs);a=policy.sample()
                act.copy_(torch.clamp(target+.2*torch.tanh(a),lo,hi))
                for _ in range(10):wp.capture_launch(cap.graph)
                wp.synchronize()
                fail=(q[:,2]<.12)|(q[:,3].abs()<.75)
                reward=torch.exp(-4*(v[:,0]-.215)**2)-.002*a.square().sum(1)-2.*fail.float()
                roll.append((obs,a,policy.log_prob(a).sum(1),value(obs),reward,fail))
                if fail.any():
                    reset_mask=wp.from_torch(fail.contiguous(),dtype=wp.bool)
                    mw.reset_data(model,d,reset_mask)
                    q[fail]=torch.as_tensor(initial[:19],device=q.device)
                    v[fail]=torch.as_tensor(initial[19:],device=v.device)
                    for arr in (h,prev,reaction):wp.to_torch(arr)[fail]=0.
            tail=value(observe());adv=0.;ret=[]
            for o,a,old,z,r,done in reversed(roll):
                live=(~done).float()
                adv=r+.99*live*tail-z+.99*.95*live*adv
                ret.append(adv+z);tail=z
            y=torch.cat(ret[::-1]);obs,a,log0,v0,r,dead=map(torch.cat,zip(*roll))
            adv=y-v0;adv=(adv-adv.mean())/(adv.std()+1.e-8)
        for _ in range(4):
            for j in torch.randperm(len(y),device='cuda').split(1024):
                ratio=torch.exp(dist(obs[j]).log_prob(a[j]).sum(1)-log0[j])
                loss=-torch.minimum(ratio*adv[j],ratio.clamp(.8,1.2)*adv[j]).mean()+.5*((value(obs[j])-y[j])**2).mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_([*actor.parameters(),*critic.parameters()],.5);opt.step()
        history.append(dict(mean_reward=float(r.mean()),falls=int(dead.sum()),loss=float(loss.detach())))
    out=DATA/'artifacts'/('L6_ppo_'+mode);out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),source=head()),out/'actor.pt')
    return dict(ok=True,passed=history[-1]['falls']==0,mode=mode,updates=8,ppo_decisions=8*n*horizon,
                physics_steps=8*n*horizon*100,epochs=history,scope='short locomotion regression only')

if __name__=='__main__':print(json.dumps(train(sys.argv[1]),allow_nan=False))
