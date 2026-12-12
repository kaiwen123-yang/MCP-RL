"""P03-dev-E10 mirror reward extensions, matched, from-scratch multi-command PPO on rigid Go2."""
from pathlib import Path
import json
import os
import sys
import time
import traceback

from p02x.resident import ROOT, PLAN, read, FLAGS
from p02x.storage import check, now
from p02x.ladder import sha
from p03.cmd_common import (N, DT, PHASE, SPEC, UPDATES, Plant, draw, command, mirror_indices,
                            digest, observation, net, warning_counts, save, check_job as original_job, provenance)


ARMS = ('dwell','quiet','restart')
SEEDS = (7321,7322,7323)
PILOT = 7325
REWARD = dict(
    entrance='Last 10 commanded motion steps: 7 forward >=.65 request, projected progress >=.55 requested, whole pre-stop >=.50.',
    dwell='Ineligible stop earns no speed term. Both planar endpoint and last 20ms displacement speed <=.05 m/s. Up to .70 over 11 endpoints plus .65 while held. Recovery requires a held terminal streak.',
    sampling='Same E09 mirror training schedule. seed+1,episode-1,pair+30,field+3 may reuse a scalar generator key. Cross-field dependence is retained. Independent test tuples use a new SeedSequence table.',
    quiet='During zero commands penalize action slew and joint rate proxy for limb motion. No direct foot-slip measure.',
    restart='After dwell, speed >=.8 command for 11 frames within 75. Both integrated speed and actual progress >=half nominal in first 50.',
    inference='E09 mirror unchanged. No plant truth, episode schedule or reward memory in observations.')
EVENTS = ('stop_entries','admitted_entries','admitted_stop_frames','low_speed_frames',
          'first_dwell_11','sustained_stop_frames','release_after_dwell','restart_speed_11',
          'progress_at_one_second','joint_restart_hits')


def check_job(arm,seed):
    check(arm in ARMS and (seed in SEEDS or (seed==PILOT and arm=='restart'))
          and os.environ.get('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'unregistered E10 job')
    cfg = original_job('mirror',seed) if seed in SEEDS else read(PLAN/'rigid.json')
    check((N,UPDATES,DT,cfg['rollout'],cfg['epochs'],cfg['minibatch'],cfg['episode_decisions'])==
          (512,512,.02,32,4,2048,600),'E10 budget')
    return cfg


class StopLedger:
    """Reward-only state, retained across PPO updates and cleared on episode reset."""
    def __init__(self,device):
        import torch
        self.history = torch.zeros((N,10,3),device=device)
        self.distance = torch.zeros((N,2),device=device)
        self.progress = torch.zeros((N,3),device=device)
        self.streak = torch.zeros(N,dtype=torch.long,device=device)
        self.fast = torch.zeros_like(self.streak)
        self.admitted = torch.zeros(N,dtype=torch.bool,device=device)
        self.held = torch.zeros_like(self.admitted)
        self.reached = torch.zeros_like(self.admitted)
        self.paid = torch.zeros_like(self.admitted)
        self.previous_stop = torch.zeros_like(self.admitted)

    def reset(self,done):
        for tensor in vars(self).values():
            tensor[done] = 0

    def step(self,arm,stopped,speed,forward,lateral,advance,secant2,turn_rate,joint_rate,
             action,last,terminal,release_age):
        import torch
        # The stop command must have been preceded by real forward travel.
        entry = stopped & ~self.previous_stop
        hist = self.history.sum(1)
        admission = (entry & ~terminal & (hist[:,2]>=7.) & (hist[:,1]>0.) &
                     (hist[:,0]>=.55*hist[:,1]) & (self.distance[:,1]>0.) &
                     (self.distance[:,0]>=.50*self.distance[:,1]))
        self.admitted |= admission
        allowed = stopped & self.admitted & ~terminal
        planar2 = forward.square()+lateral.square()
        low = allowed & (planar2<=.05**2) & (secant2<=.05**2)
        previous_hold = self.streak>=11
        self.streak.copy_(torch.where(low,self.streak+1,0))
        sustained = self.streak>=11
        first = sustained & ~self.held
        self.held |= sustained
        leaving = self.previous_stop & ~stopped
        self.held.copy_(torch.where(leaving,previous_hold,self.held))
        release = leaving & self.held & ~terminal
        self.previous_stop.copy_(stopped)
        moving = ~stopped & ~terminal
        ask = DT*speed
        self.history.copy_(self.history.roll(-1,1))
        self.history[:,-1,:] = torch.stack((advance*moving,ask*moving,
                                             (moving & (forward>=.65*speed)).float()),1)
        self.distance += self.history[:,-1,:2]
        correct = -1.8*(stopped & ~allowed)*torch.exp(-24*forward.square())
        correct += .85*allowed*torch.exp(-90*planar2-5*turn_rate.square())
        correct += .70*self.streak.clamp_max(11).float()/11. + .65*sustained
        slew = (action-last).square().mean(1)
        limb = joint_rate.square().mean(1)
        if arm in ('quiet','restart'):
            correct -= stopped*(.20*(1.-torch.exp(-8*slew))+.35*(1.-torch.exp(-.15*limb)))

        valid = self.held & moving & (release_age>=0) & (release_age<75)
        early = valid & (release_age<50)
        self.progress += torch.stack((advance,DT*forward,ask),1)*early[:,None]
        high = valid & (forward>=.8*speed)
        self.fast.copy_(torch.where(high,self.fast+1,0))
        hit = (self.fast>=11) & ~self.reached
        self.reached |= hit
        sufficient = ((self.progress[:,0]>=.5*self.progress[:,2]) &
                      (self.progress[:,1]>=.5*self.progress[:,2]) & (self.progress[:,2]>0.))
        one_second = sufficient & valid & (release_age==49)
        joint = valid & self.reached & sufficient & (release_age>=49) & ~self.paid
        self.paid |= joint
        if arm=='restart':
            progress_score = (advance/(.80*ask).clamp_min(.0001)).clamp(0.,1.)
            recovery = self.fast.clamp_max(11).float()/11.
            correct += .65*recovery*progress_score*torch.exp(-60*(forward-speed).square()-32*lateral.square())
            correct += 3.*joint
        counts = torch.stack((entry,admission,allowed,low,first,sustained,release,hit,one_second,joint),1)
        diagnostic = torch.stack((correct,stopped*slew,stopped*limb),1)
        return correct,counts,diagnostic


def train(arm,seed,out):
    from p02x.rigid_train import qualification
    import torch
    from torch import nn
    from torch.distributions import Normal
    gate = qualification()
    cfg = check_job(arm,seed)
    check(gate['passed'],'rigid prerequisite')
    total_updates = 24 if seed == PILOT else UPDATES
    torch.set_num_threads(1)
    sim = Plant(N,cfg)
    q,v = sim.q,sim.v
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    actor,critic = net(12),net(1)
    logstd = nn.Parameter(torch.full((12,),-.9,device='cuda'))
    params = [*actor.parameters(),*critic.parameters(), logstd]
    optimizer = torch.optim.Adam(params,lr=cfg['lr'], eps=1.e-5)
    check(not optimizer.state, 'optimizer not fresh')
    initial_weights = digest(*params)
    start_readout = actor[-1].weight.detach().clone()
    index = torch.arange(N,device='cuda')
    serial = torch.zeros_like(index)
    plan = draw(index,serial,seed)
    check(torch.equal(plan[::2,2],-plan[1::2,2]) and torch.equal(plan[::2,6],-plan[1::2,6])
          and torch.equal(plan[::2,3:6],plan[1::2,3:6]), 'unpaired schedule')
    clock = torch.zeros_like(index)
    horizon = plan[:,8].long().clone()
    phase = plan[:,7].clone()
    heading = torch.zeros(N,device='cuda')
    gyro_err = torch.zeros_like(heading)
    reference = q[:,:2].clone()
    last = torch.zeros(N,12,device='cuda')
    ix,sign = mirror_indices('cuda')
    ledger = StopLedger('cuda')
    spec = dict(SPEC,id='P03-dev-E10',arms=ARMS,seeds=SEEDS,updates=total_updates,
                first_truncation='300-599 decisions async, later 600',controls=REWARD,
                eval=(24,) if seed==PILOT else SPEC['eval'])
    start = dict(id=out.name,seed=seed,arm=arm,spec=spec,pilot=seed==PILOT,
                 observation_arm='mirror',reward_terms=ARMS[:ARMS.index(arm)+1],
                 initial_sha256=initial_weights,optimizer_start=0,initial_state_sha256=digest(q,v),
                 original_train_sha256=sha(ROOT/'scripts/p03/cmd_train.py'),
                 schedule_sha256=digest(plan), distinct_initial_timeouts=int(horizon.unique().numel()),
                 driver=sha(Path(__file__)),source_files=provenance(),device=torch.cuda.get_device_name(),
                 rigid_gate=gate,at=now(),pid=os.getpid(),slots=os.environ['W61_SLOTS'],**FLAGS)
    save(out/'start.json',start)

    def observe(cmd):
        return observation(q[:,7:]-sim.neutral,v[:,6:],v[:,3:6],gyro_err,last,cmd,phase,'mirror')

    def restart(done):
        before = q[~done].clone(),v[~done].clone()
        sim.reset(done)
        check(torch.equal(q[~done],before[0]) and torch.equal(v[~done],before[1]),'neighbor reset')
        serial[done] += 1
        next_plan = draw(index[done],serial[done],seed)
        plan[done] = next_plan
        phase[done] = next_plan[:,7]
        ledger.reset(done)
        horizon[done] = 600
        clock[done] = 0
        heading[done] = 0.
        gyro_err[done] = 0.
        reference[done] = sim.q0[:2]
        last[done] = 0.

    def distribution(inputs):
        return Normal(actor(inputs),logstd.exp(),validate_args=False)

    def checkpoint(update):
        path = out/f'update-{update:06d}.pt'
        tmp = out/'pending.pt'
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),optimizer=optimizer.state_dict(),
                        logstd=logstd.detach(),seed=seed,arm=arm,update=update,source_files=start['source_files'],
                        initial_sha256=initial_weights,schedule_sha256=start['schedule_sha256'],
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),episode_serial=serial,
                        observation_arm='mirror',reward_terms=start['reward_terms'],driver=start['driver'],
                        episode_clock=clock,horizon=horizon,plan=plan,phase=phase,heading=heading,
                        gyro_err=gyro_err,reference=reference,last=last,reward_memory=vars(ledger),
                        totals=totals,first_warning=first_warning,
                        boundary='optimizer and RNG state, restart with independent episodes; no exact simulator snapshot'),tmp)
        tmp.replace(path)
        result = torch.load(path,weights_only=True,map_location='cpu')
        check(result['update']==update and result['initial_sha256']==initial_weights and
              result['schedule_sha256']==start['schedule_sha256'] and
              all(torch.equal(w.detach().cpu(), result['actor'][k]) for k,w in actor.state_dict().items()) and
              all(torch.equal(w.detach().cpu(), result['critic'][k]) for k,w in critic.state_dict().items()) and
              torch.equal(logstd.detach().cpu(),result['logstd']) and
              len(result['optimizer']['state'])==len(params) and
              all(int(state['step'])==32*update for state in result['optimizer']['state'].values()),
              'checkpoint round trip')
        return dict(name=path.name, sha256=sha(path), bytes=path.stat().st_size)

    t0 = time.perf_counter()
    totals = {}
    first_warning = None
    for update in range(1,total_updates+1):
        begin = time.perf_counter()
        transitions = []
        event_list = []
        diagnostic_list = []
        with torch.no_grad():
            for j in range(cfg['rollout']):
                cmd = command(plan,clock)
                x = observe(cmd)
                pol = distribution(x)
                raw = pol.sample()
                a = raw.tanh()
                before_xy = q[:,:2].clone()
                up,fall,bad,invalid,warn = sim.step(a,plan[:,6],plan[:,5])
                check(not bool(invalid.any()),'nonfinite plant, retain ticket for review')
                terminal = fall|bad
                speed,omega,cue = cmd.unbind(1)
                stopped = speed==0
                resuming = (clock>=plan[:,4]) & (clock<plan[:,4]+30)
                # Current command is public. Post-step motion is reward only.
                heading.add_(DT*omega)
                gyro_err.add_(DT*(v[:,5]-omega))
                c,s = heading.cos(),heading.sin()
                reference += DT*torch.stack((speed*c,speed*s),1)
                forward = c*v[:,0]+s*v[:,1]
                lateral = -s*v[:,0]+c*v[:,1]
                delta = q[:,:2]-reference
                cross = -s*delta[:,0]+c*delta[:,1]
                w,xq,yq,zq = q[:,3:7].unbind(1)
                yaw = torch.atan2(2*(w*zq+xq*yq),1.-2*(yq*yq+zq*zq))
                err = (forward-speed).abs()
                reward = (1.8*torch.exp(-24*err.square())+.60*up
                          +.52*torch.exp(-6.*(v[:,5]-omega).square())
                          -.55*(1.-torch.exp(-42*lateral.square()))-.30*(1.-torch.exp(-10*cross.square()))
                          -.35*(1.-torch.exp(-8*(yaw-heading).square()))-.25*lateral.square()
                          -.02*v[:,3:5].square().sum(1)-20*(q[:,2]-.29).square()
                          -.008*(last-a).square().sum(1)-.0003*v[:,6:].square().sum(1)-5.*terminal.float())
                reward += .85*resuming*torch.exp(-60*err.square()-32*lateral.square())
                displacement = q[:,:2]-before_xy
                advance = c*displacement[:,0]+s*displacement[:,1]
                extra,events,diagnostics = ledger.step(arm,stopped,speed,forward,lateral,advance,displacement.square().sum(1)/(DT*DT),
                    v[:,5],v[:,6:],a,last,terminal,clock-plan[:,4].long())
                reward += extra
                event_list.append(events)
                diagnostic_list.append(diagnostics)
                last.copy_(a)
                phase.add_(PHASE)
                clock.add_(1)
                timeout = clock>=horizon
                done = terminal|timeout
                boot = critic(observe(command(plan,clock))).flatten()
                transitions.append((x,raw,pol.log_prob(raw).sum(1),critic(x).flatten(),reward,terminal,done,boot,
                    fall,bad,timeout&~terminal&(horizon==600),timeout&~terminal&(horizon<600),
                    err,lateral.abs(),(yaw-heading).abs(),stopped,resuming,cue>0,omega>0,omega<0,warn))
                if bool(done.any()):
                    restart(done)
            adv = torch.zeros_like(heading)
            returns = []
            for x,a,lp,old,r,term,done,boot,*_ in reversed(transitions):
                adv = r+.99*boot*(~term)-old+.99*.95*adv*(~done)
                returns.append(adv+old)
            values = torch.cat(returns[::-1])
            (x,a,lp,old,r,term,done,_,falls,violations,complete,partial,speed_abs,lat_abs,yaw_abs,
             stop,restart_mask,pulse,left,right,flags) = map(torch.cat,zip(*transitions))
            adv = values-old
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            check(bool(torch.isfinite(values).all()) and bool(torch.isfinite(x).all()),'nonfinite rollout')
        for _ in range(cfg['epochs']):
            for ids in torch.randperm(len(x),device='cuda').split(cfg['minibatch']):
                obs = x[ids]
                policy = distribution(obs)
                ratio = (policy.log_prob(a[ids]).sum(1)-lp[ids]).exp()
                surrogate = -torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                vf = critic(obs).flatten()
                vloss = (vf-values[ids]).square().mean()
                # All arms execute the same extra forward pass. There are no extra
                # environment transitions or PPO gradients from relabeled actions.
                reflected = obs[:,ix]*sign
                symmetry = (actor(reflected).tanh()-policy.mean.tanh()[:,ix[:12]]*sign[:12]).square().mean()
                coeff = .20
                loss = surrogate+.5*vloss-.002*policy.entropy().sum(1).mean()+coeff*symmetry
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optimizer.step()
        sim.wp.synchronize()
        torch.cuda.synchronize()
        flags_count = warning_counts(flags)
        if flags_count['any'] and first_warning is None:
            hit = int(torch.nonzero(flags,as_tuple=False)[0,0])
            first_warning = dict(update=update, decision=hit//N, world=hit%N, bits=int(flags[hit]))
        stat = dict(falls=int(falls.sum()),joint_limit_events=int(violations.sum()),complete=int(complete.sum()),
             partial=int(partial.sum()),stop=int(stop.sum()),recovery=int(restart_mask.sum()),cue=int(pulse.sum()),
             left=int(left.sum()),right=int(right.sum()),**{'warn_'+k:v for k,v in flags_count.items()})
        stat.update(dict(zip(EVENTS,torch.cat(event_list).sum(0).cpu().tolist())))
        diagnostics = torch.cat(diagnostic_list).sum(0).cpu().tolist()
        for k,window_count in stat.items():
            totals[k] = totals.get(k,0)+window_count
        decisions = update*N*cfg['rollout']
        elapsed = time.perf_counter()-t0
        row = dict(id=out.name,source=start['source_files']['source'],update=update,at=now(),policy_decisions=decisions,
            feedback_steps=decisions*10,physics_steps=decisions*100,optimizer_steps=int(optimizer.state[params[0]]['step']),
            mean_stop_restart_terms=diagnostics[0]/len(r),
            stop_action_slew_mse=diagnostics[1]/stat['stop'] if stat['stop'] else None,
            stop_joint_rate_mse=diagnostics[2]/stat['stop'] if stat['stop'] else None,
            mean_reward=float(r.mean()),speed_mae=float(speed_abs.mean()),abs_lateral=float(lat_abs.mean()),
            heading_mae=float(yaw_abs.mean()),actor_delta=float((actor[-1].weight.detach()-start_readout).norm()),
            actor_loss=float(surrogate.detach()),critic_loss=float(vloss.detach()),grad_norm=float(norm),
            mirror_residual=float(symmetry.detach()),totals=totals,counts=stat,first_warning=first_warning,
            elapsed_s=elapsed,decisions_s=decisions/elapsed,last_update_s=time.perf_counter()-begin,
            torch_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        check(row['actor_delta']>0 and row['optimizer_steps']==32*update,'missing update')
        if update==1 or update%64==0 or update==total_updates:
            row['checkpoint'] = checkpoint(update)
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        save(out/'live.json',row)
        print(json.dumps(row,allow_nan=False),flush=True)
    check(update==total_updates and 'checkpoint' in row and row['checkpoint']['name']==f'update-{total_updates:06d}.pt' and sha(out/row['checkpoint']['name'])==row['checkpoint']['sha256'],'terminal checkpoint not recorded')
    result = dict(row,ok=True,passed=False,training_complete=True,initial_sha256=initial_weights,
             schedule_sha256=start['schedule_sha256'],scope='rigid command PPO, numerical warning windows retained',**FLAGS)
    save(out/'receipt.json',result)


if __name__=='__main__':
    name,number = sys.argv[1],int(sys.argv[2])
    check_job(name,number)
    path = ROOT/'work/p03'/f'P03-dev-E10-{name}-{number}'
    path.mkdir(parents=True,exist_ok=False)
    try:
        train(name,number,path)
    except BaseException:
        save(path/'interruption.json',dict(at=now(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise
