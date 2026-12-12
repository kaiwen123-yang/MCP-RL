"""B10 development readouts. Same-law leave-one-parent-out, no policy updates."""
from pathlib import Path
from itertools import product
import csv
import json
import os
import traceback

import numpy as np

from p02x.resident import ROOT, POOL, read, head, FLAGS
from p02x.ladder import sha
from p02x.storage import check, now
from p03.cmd_common import save

ID = 'P04-dev-B10'
SOURCE = 'P04-dev-B09rank'
OUT = ROOT/'work/p04'/ID
CALIBRATION = ROOT.parent/'MCP-RL-p03-ce85451ff4dc/work/p03/P03-dev-B06'
# cbd395d8:results/terrain_memory/p03/resume/observed/B06.json
PINS = dict(cap_slow='a02b25bc2862d03227472feea69f861960fb33d5ac5f9688dca75d58d6e75657',
            dual_a='565f797b8d5400f6fc7393804f3e6fddb6a7bdcdd40826b24b6fdc7b052e8ef8',
            dual_b='30a3e2cb21254d0fe56ef1353d24aed9e84a465bd12779bf2f7cdf84da0a5075',
            dual_transfer='b2777cf3813a1a35c23eea566b6954296c0685603811b3f7c0a556d4d46d97d5')
LAWS = tuple(PINS)
AGES = (.6,3.,10.)
DEPTH = (3.,4.,4.25,4.5,4.75)
NAMES = ('A','B')
TARGET = (60,100)
GRID = list(product(LAWS,range(4),AGES,NAMES))
LAW,PARENT,AGE,HIST = map(np.array,zip(*GRID))
N,A = len(GRID),len(DEPTH)
ARMS = ('fixed','height','age','height_age','free_history','pressure','wrong_patch','shuffle')
METHODS = (*ARMS,'calibrated_prior')
SENSORS = dict(main=(1.,5.,.5,1.),quant_only=(1.,0.,.1,0.),coarse=(10.,10.,1.,2.))
RIDGE = .01
CAP = 110.
PROTOCOL = dict(
    grid='4 parents x 4 laws x 3 ages x 2 preparations x 5 depths. Two targets share the same physical slots.',
    split='Hold all ages and histories of one parent out. Fit separately within a known synthetic law. '
          'Only whole six-context parent-law sets enter the balanced comparison. Keep all missing counts. '
          'Require at least two training parents. No transfer or independent physical material claim.',
    observations='Last range at -2 ms in mm, log age, 16 free-depth differences over 160 ms. '
                 'Five kHz force averaged to 500 Hz with left padding, rounded and clipped below at zero. '
                 'Full measured prefix right-aligned and zero-padded to the acquisition buffer length, plus duration. '
                 'Synthetic perturbations shared by paired A/B, pressure shared across ages.',
    sensors_height_quant_um_noise_um_pressure_quant_N_noise_N=SENSORS,
    models='One centered multioutput ridge solve per mask, same padded width and rows. '
           'RMS scale per feature block on training parents only. Penalty .01 times training count. '
           'Predict both RMSEs and worst-grid peak for every depth. No tuning or neural-network search. '
           'Fixed is intercept-only ranking. The separately frozen fixed action never changes with the menu.',
    pressure='pressure adds the pressure prefix to the height, age and free-depth series. '
             'wrong_patch swaps A/B within a parent and age. shuffle uses another training parent only, '
             'matched age, with deterministic donor selection independent of targets.',
    prior='Known law family. B06 synthetic independent plate fit and the measured pressure prefix. '
          'Separate physical-model comparator outside the matched statistical model budget. '
          'No true B09 hidden state is passed to any estimator.',
    feasibility='Common predicted menu for every method. Per-depth worst positive peak residual from '
                'inner leave-one-training-parent-out height_age predictions, added to the outer peak '
                'prediction. Admit at <=110 N only if every outer training example passed all nonpeak tests. '
                'This empirical bound is not a coverage guarantee. Raw predictions are reported separately.',
    menus='truth_history intersects A/B at one age. truth_age intersects three ages of one history. '
          'truth_own reveals an individual admissible menu. All three are hindsight diagnostics. '
          'estimated is predictive. unrestricted omits screening. training_fixed minimizes training '
          'mean RMSE over actions admissible for every training example, then executes without retargeting.',
    costs='RMSE in N. Sum accepted valid costs, count invalid choices, refusals and missing cases separately. '
          'Full-population sensitivity uses zero-support target RMS as the refusal and missing reference, '
          'and either one or two such units for invalid choices. These are declared loss scenarios, '
          'not measured rejection costs. Invalid selected RMSE is also retained.',
    limits='Development only. No independent sensor-noise calibration or control deployment. '
           'No expansion to hidden-state networks. A/B changes only in available menus are distinct '
           'from changed rankings. A 1 N finest-grid margin alone is not a multigrid reversal.')


def load_source():
    f = POOL/'jobs'/(SOURCE+'.json')
    ticket = read(f)
    check(ticket['job']==SOURCE and ticket['state']=='ended' and ticket['exit_code']==0,'B09 not closed')
    root = Path(ticket['runtime'])
    check(root.parent==ROOT.parent and root.name.startswith('MCP-RL-p04-'),'B09 source')
    folder = root/'work/p04'/SOURCE
    report = read(folder/'summary.json')
    check(report.get('id',SOURCE)==SOURCE and report.get('ok',True),'B09 failed')
    files = {k:sha(folder/k) for k in ('normal.csv','trace.npz')}
    check(all(report['files'][k]==v for k,v in files.items()),'B09 input hash')
    prior = {}
    for law,v in PINS.items():
        path = CALIBRATION/(law+'-fit.json')
        check(sha(path)==v,'B06 calibration drift')
        cfg = read(path)
        check(cfg['fit_eligible'] and cfg['active_full_rank'],'ineligible prior')
        prior[law] = np.asarray(cfg['inverse_parameters'],float)
    with (folder/'normal.csv').open(encoding='utf-8-sig',newline='') as f0:
        rows = list(csv.DictReader(f0))
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        traces = {k:z[k] for k in ('lengths','force_N','free_m','dt_s')}
    origin = dict(parent=SOURCE,folder=str(folder),ticket_sha256=sha(f),
                  summary_sha256=sha(folder/'summary.json'),files=files,prior_pins=PINS)
    return rows,traces,prior,origin,report


def parse(rows,traces):
    order = {x:i for i,x in enumerate(GRID)}
    ids = np.full(N,-1,int)
    ok,valid,other,seen = [np.zeros((N,A),bool) for _ in range(4)]
    y = np.full((N,A,3),np.nan)
    for r in rows:
        i = order[(r['law'],int(r['parent']),float(r['age_s']),r['history'])]
        j = DEPTH.index(float(r['depth_mm']))
        check(not seen[i,j],'duplicate slot')
        seen[i,j] = True
        if not int(r['valid']):
            check(not int(r['admissible'] or 0),'invalid slot admitted')
            continue
        t = int(r['trace_id'])
        check(0<=t<N and ids[i] in (-1,t),'trace identity')
        ids[i] = t
        valid[i,j] = True
        ok[i,j],other[i,j] = int(r['admissible']),int(r['nonpeak_ok'])
        y[i,j] = [float(r[k]) for k in ('rmse60_N','rmse100_N','worst_peak_N')]
        check(np.isfinite(y[i,j]).all() and np.min(y[i,j])>=0. and
              ok[i,j]==(other[i,j] and y[i,j,2]<=CAP),'B09 admission mismatch')
    check(seen.all() and len(rows)==480,'scheduled slots')
    check(len(np.unique(ids[ids>=0]))==np.sum(ids>=0),'aliasing traces')
    active = valid.reshape(16,6*A).all(1).repeat(6)
    check(traces['free_m'].shape==(N,17) and traces['force_N'].shape[0]==N and
          traces['lengths'].shape==(N,) and np.isclose(float(np.asarray(traces['dt_s']).item()),.0002),
          'sensor layout')
    for i in np.flatnonzero(active&(HIST=='A')):
        a,b = ids[i:i+2]
        check(traces['lengths'][a]==traces['lengths'][b] and
              np.max(np.abs(traces['free_m'][a]-traces['free_m'][b]))<=1.01e-9,'unmatched free range')
    return dict(traces=traces,ids=ids,truth=y,valid=valid,ok=ok,other=other,active=active)


def observations(data,sensor):
    height_q,height_sd,force_q,force_sd = SENSORS[sensor]
    traces,ids,active = data['traces'],data['ids'],data['active']
    width = (traces['force_N'].shape[1]+9)//10
    x = np.zeros((N,19+width))
    measured = {}
    for i in np.flatnonzero(active):
        t = ids[i]
        p = int(PARENT[i])
        # Use shared errors for matched histories. Age cannot be inferred from a pressure-noise key.
        noise = np.random.default_rng(997100+p*3+AGES.index(AGE[i])).normal(0,height_sd,17)
        z = traces['free_m'][t,::-1]*1.e6
        height = np.rint((z+noise)/height_q)*height_q/1000.
        n = int(traces['lengths'][t])
        check(0<n<=traces['force_N'].shape[1],'prefix length')
        raw = traces['force_N'][t,:n]
        f = np.pad(raw,((-n)%10,0)).reshape(-1,10).mean(1)
        eps = np.random.default_rng(990700+p).normal(0.,force_sd,len(f))
        obs = np.maximum(0.,np.rint((f+eps)/force_q)*force_q)
        measured[i] = obs
        x[i,:19] = np.r_[height[0],np.log(AGE[i]),np.diff(height),len(obs)*.002]
        x[i,-len(obs):] = obs
    check(np.isfinite(x).all(),'nonfinite pre-query signal')
    tied = np.flatnonzero(active&(HIST=='A'))
    check(np.array_equal(x[tied,:18],x[tied+1,:18]),'quantized paired range leaks history')
    for i in np.flatnonzero(active&(AGE!=AGES[0])):
        check(np.array_equal(measured[i],measured[i-2]),'age-specific pressure drift')
    return x,measured


def mask_inputs(x,train,test,arm):
    z = np.zeros_like(x)
    if arm not in ('fixed','age'):
        z[:,0] = x[:,0]
    if arm not in ('fixed','height'):
        z[:,1] = x[:,1]
    if arm in ('free_history','pressure','wrong_patch','shuffle'):
        z[:,2:18] = x[:,2:18]
    donor = np.full(N,-1,int)
    if arm in ('pressure','wrong_patch','shuffle'):
        for i in np.r_[train,test]:
            j = int(i)
            if arm=='wrong_patch':
                j ^= 1
                check(PARENT[j]==PARENT[i] and AGE[j]==AGE[i] and HIST[j]!=HIST[i],'wrong pair')
            elif arm=='shuffle':
                pool = train[(PARENT[train]!=PARENT[i])&(AGE[train]==AGE[i])]
                # One donor identity across all three ages of a preparation.
                j = int(np.random.default_rng(909000+int(PARENT[i])*2+int(HIST[i]=='B')).choice(pool))
                check(j in train and PARENT[j]!=PARENT[i],'shuffle leakage')
            donor[i] = j
            z[i,18:] = x[j,18:]
    return z,donor


def predict(x,y,train,test):
    # One centered dual solve. Block normalization keeps a long pressure record
    # from acquiring a larger prior simply by having more time samples.
    mean = x[train].mean(0)
    z = x-mean
    for block,floor in [(slice(0,1),.005),(slice(1,2),.1),(slice(2,18),.005),
                        (slice(18,19),.002),(slice(19,None),1.)]:
        size = z[train,block]
        z[:,block] /= max(floor*np.sqrt(size.shape[1]),np.sqrt((size**2).sum(1).mean()))
    a,b = z[train],z[test]
    target = y[train].reshape(len(train),-1)
    bias = target.mean(0)
    beta = np.linalg.solve(a@a.T+np.eye(len(a))*RIDGE*len(a),target-bias)
    return (bias+(b@a.T)@beta).reshape(len(test),*y.shape[1:])


def bound(x,y,other,train,test):
    # No holdout labels enter this stage, even for conservatism calibration.
    z,_ = mask_inputs(x,train,test,'height_age')
    errors = []
    for parent in np.unique(PARENT[train]):
        a = train[PARENT[train]!=parent]
        b = train[PARENT[train]==parent]
        errors.append(y[b,:,2]-predict(z,y[:,:,2],a,b))
    residuals = np.concatenate(errors)
    pad = np.maximum(0.,residuals.max(0))
    base = predict(z,y[:,:,2],train,test)
    pass_other = other[train].all(0)
    return base,pad,pass_other,np.max(np.abs(residuals),axis=0)


def prior_estimates(measured,params):
    from p03.soil_core import age,propagate
    goal = np.sin(np.pi*np.arange(1,3201)/3200.)**2
    result = np.full((N,A,3),np.nan)
    for i,f in measured.items():
        law = params[str(LAW[i])]
        initial,_,_ = propagate(np.zeros(4),law,.002,f,True,0.)
        state = age(initial,law,float(AGE[i]))
        for j,depth in enumerate(DEPTH):
            _,force,_ = propagate(state,law,.16/3200,.001*depth*goal,False,0.)
            result[i,j] = [np.sqrt(np.mean((force-t*goal)**2)) for t in TARGET]+[force.max()]
    return result


def fit(data,sensor,params):
    x,measured = observations(data,sensor)
    y,other,active = data['truth'],data['other'],data['active']
    pred = np.full((len(METHODS),N,A,3),np.nan)
    donor = np.full((len(ARMS),N),-1,int)
    base,pad,errors = [np.full((N,A),np.nan) for _ in range(3)]
    fixed = np.full((N,2),-1,int)
    nonpeak = np.zeros((N,A),bool)
    ready = np.zeros(N,bool)
    folds = []
    for law,held in product(LAWS,range(4)):
        train = np.flatnonzero(active&(LAW==law)&(PARENT!=held))
        test = np.flatnonzero(active&(LAW==law)&(PARENT==held))
        parents = np.unique(PARENT[train])
        record = dict(law=law,held=held,train=parents.tolist(),train_rows=len(train),test_rows=len(test))
        folds.append(record)
        if not len(test) or len(parents)<2:
            record.update(state='missing_test' if not len(test) else 'insufficient_training')
            continue
        check(held not in parents and len(test)==6,'parent split')
        ready[test] = True
        for m,arm in enumerate(ARMS):
            z,who = mask_inputs(x,train,test,arm)
            donor[m,test] = who[test]
            pred[m,test] = predict(z,y,train,test)
            if arm in ('fixed','age','height','height_age','free_history'):
                check(np.allclose(pred[m,test[::2]],pred[m,test[1::2]],rtol=0,atol=1e-9),
                      'geometry identified paired condition')
        base[test],pad[test],nonpeak[test],errors[test] = bound(x,y,other,train,test)
        check(np.allclose(base[test],pred[ARMS.index('height_age'),test,:,2]),'shared admission model')
        allowed = np.flatnonzero(data['ok'][train].all(0))
        if len(allowed):
            cost = y[train,:,:2].mean(0)
            fixed[test] = allowed[cost[allowed].argmin(0)]
        record.update(state='complete',pressure_samples=x.shape[1]-19,common_train_depths=allowed.tolist(),
                      train_fixed=fixed[test[0]].tolist(),peak_pad_N=pad[test[0]].tolist(),
                      maximum_absolute_peak_error_N=errors[test[0]].tolist(),
                      nonpeak_pass=nonpeak[test[0]].tolist())
    if ready.any():
        pred[-1] = prior_estimates({i:f for i,f in measured.items() if ready[i]},params)
    check(np.isfinite(pred[:,ready]).all(),'nonfinite scores')
    estimated = nonpeak&(base+pad<=CAP)
    return dict(pred=pred,features=x,donor=donor,fixed=fixed,base=base,pad=pad,errors=errors,
                nonpeak=nonpeak,ready=ready,estimated=estimated),folds


def mean(x):
    return float(np.mean(x)) if len(x) else None


def admissibility(data,r,mask):
    truth = data['ok']
    ready = r['ready']&mask
    report = dict(scheduled=int(mask.sum()*A),valid=int(data['valid'][mask].sum()),
                  accounted=int(ready.sum()*A),missing=int((mask&~ready).sum()*A),
                  eligible=int(truth[ready].sum()))
    for label,decision in [('estimated',r['estimated']),('unbuffered',r['nonpeak']&(r['base']<=CAP))]:
        take = ready[:,None]&decision
        deny = ready[:,None]&~decision
        report[label] = dict(admit=int(take.sum()),deny=int(deny.sum()),
                             false_admit=int((take&~truth).sum()),false_deny=int((deny&truth).sum()),
                             nonempty=int((ready&decision.any(1)).sum()),
                             multiple=int((ready&(decision.sum(1)>=2)).sum()),
                             valid_menu=int((ready&(decision&truth).any(1)).sum()))
    delta = np.abs(r['base'][ready]-data['truth'][ready,:,2])
    report.update(peak_mae_N=mean(delta.ravel()),peak_max_error_N=float(delta.max()) if delta.size else None)
    return report


def menu_set(data,r):
    truth = data['ok']
    common_ab = truth.reshape(-1,2,A).all(1).repeat(2,axis=0)
    common_age = truth.reshape(-1,3,2,A).all(1,keepdims=True).repeat(3,axis=1).reshape(N,A)
    return dict(truth_history=common_ab,truth_age=common_age,truth_own=truth,
                estimated=r['estimated'],unrestricted=np.ones_like(truth))


def choose(cost,menu,ready):
    choice = np.full(len(ready),-1,int)
    use = ready&menu.any(1)
    choice[use] = np.where(menu[use],cost[use],np.inf).argmin(1)
    return choice


def oracle(data,r):
    """Within-pair optimum changes, and separately the comparison over waiting ages."""
    rows = []
    for kind,sets in [('history',np.arange(N).reshape(-1,2)),
                      ('age',np.arange(N).reshape(-1,3,2).transpose(0,2,1).reshape(-1,3))]:
        for group,g in product(sets,range(2)):
            i = group[0]
            common = data['ok'][group].all(0)
            row = dict(kind=kind,law=LAW[i],parent=int(PARENT[i]),target_N=TARGET[g],
                       age_s=float(AGE[i]) if kind=='history' else None,
                       history=HIST[i] if kind=='age' else None,
                       complete=bool(data['valid'][group].all()),actions=int(common.sum()))
            rows.append(row)
            if not row['complete'] or not common.any():
                continue
            score = data['truth'][group,:,g]
            masked = np.where(common,score,np.inf)
            own = np.where(data['ok'][group],score,np.inf)
            opt = masked.argmin(1)
            sep = own.argmin(1)
            fixed = float(masked.mean(0).min())
            row.update(common_changed=len(set(opt))>1,own_changed=len(set(sep))>1,
                       best_fixed_N=fixed,common_value_N=fixed-float(masked.min(1).mean()),
                       own_value_N=fixed-float(own.min(1).mean()))
            if kind=='history':
                row['joint_margin_N'] = float(min(score[0,opt[1]]-score[0,opt[0]],
                                                   score[1,opt[0]]-score[1,opt[1]]))
                switching = data['ok'][group[0]]^data['ok'][group[1]]
                peak_only = switching&data['other'][group].all(0)
                row.update(menu_flips=int(switching.sum()),peak_flips=int(peak_only.sum()))
                if peak_only.any() and r['ready'][group].all():
                    gap = np.abs(data['truth'][group,:,2]-CAP).min(0)
                    row.update(min_boundary_N=float(gap[peak_only].min()),
                               exceeds_inner_error=int((peak_only&(gap>r['errors'][i])).sum()))
    summary = {}
    for kind in ('history','age'):
        raw = [z for z in rows if z['kind']==kind]
        use = [z for z in raw if 'common_value_N' in z]
        summary[kind] = dict(scheduled=len(raw),complete=sum(z['complete'] for z in raw),
             nonempty=len(use),comparable=sum(z['actions']>=2 for z in use),
             common_changed=sum(z['common_changed'] for z in use),own_changed=sum(z['own_changed'] for z in use),
             common_value_N=mean([z['common_value_N'] for z in use]),own_value_N=mean([z['own_value_N'] for z in use]))
    # A/B menu flips do not depend on the target. Count them once.
    pairs = [z for z in rows if z['kind']=='history' and z['target_N']==60 and 'menu_flips' in z]
    summary['history'].update(menu_flips=sum(z['menu_flips'] for z in pairs),
         peak_flips=sum(z['peak_flips'] for z in pairs),
         above_inner_error=sum(z.get('exceeds_inner_error',0) for z in pairs))
    return summary,rows


def assess(data,r,g,menu,choice):
    ready = r['ready']
    cost = data['truth'][:,:,g]
    issued = ready&(choice>=0)
    row = np.arange(N)
    actual = np.where(issued,cost[row,choice],np.nan)
    safe = issued&data['ok'][row,choice]
    invalid = issued&~safe
    refused = ready&~issued
    missing = ~ready
    check((safe.astype(int)+invalid+refused+missing==1).all(),'choice partition')
    best = np.where(data['ok'],cost,np.inf).min(1)
    within = np.where(menu,cost,np.inf).min(1)
    regret = np.where(safe,actual-best,np.nan)
    menu_regret = np.where(issued,actual-within,np.nan)
    reference = TARGET[g]*np.sqrt(3./8.)
    single = np.where(safe,actual,reference)
    double = np.where(invalid,2*reference,single)
    return dict(choice=choice,actual=actual,safe=safe,invalid=invalid,refused=refused,missing=missing,
                regret=regret,menu_regret=menu_regret,single=single,double=double,
                multiple=ready&(menu.sum(1)>=2))


def metrics(v,select):
    def total(k):
        return int(v[k][select].sum())
    safe = select&v['safe']
    invalid = select&v['invalid']
    signed = select&np.isfinite(v['menu_regret'])
    return dict(scheduled=int(select.sum()),missing=total('missing'),refused=total('refused'),
                invalid=total('invalid'),safe=total('safe'),multiple=total('multiple'),
                safe_RMSE_sum_N=float(v['actual'][safe].sum()),safe_RMSE_N=mean(v['actual'][safe]),
                invalid_RMSE_sum_N=float(v['actual'][invalid].sum()),
                regret_own_on_safe_N=mean(v['regret'][safe]),
                regret_assigned_menu_N=mean(v['menu_regret'][signed]),
                regret_with_choice_N=mean(v['menu_regret'][signed&v['multiple']]),
                cost_scenario_one_N=mean(v['single'][select]),cost_scenario_two_N=mean(v['double'][select]))


def outputs(data,r,sensor):
    menus = menu_set(data,r)
    select = np.ones(N,bool)
    results,summary,blocks = [],{},[]
    indices = np.arange(N)
    for g in range(2):
        for mode,menu in [*menus.items(),('training_fixed',menus['unrestricted'])]:
            summary[mode+str(TARGET[g])] = table = {}
            for m,name in enumerate(METHODS if mode!='training_fixed' else ('fixed',)):
                if mode=='training_fixed':
                    choice = r['fixed'][:,g]
                else:
                    choice = choose(r['pred'][m,:,:,g],menu,r['ready'])
                z = assess(data,r,g,menu,choice)
                table[name] = metrics(z,select)
                if mode!='training_fixed':
                    good = r['ready']
                    table[name]['prediction_mae_N'] = mean(abs(r['pred'][m,good,:,g]-data['truth'][good,:,g]).ravel())
                base = dict(sensor=sensor,target_N=TARGET[g],mode=mode,method=name)
                for law in LAWS:
                    for parent in range(4):
                        blocks.append(dict(base,law=law,parent=parent,
                                      **metrics(z,(LAW==law)&(PARENT==parent))))
                for i in indices:
                    value = int(choice[i])
                    state = ('missing' if z['missing'][i] else 'refused' if z['refused'][i]
                             else 'invalid' if z['invalid'][i] else 'safe')
                    results.append(dict(base,law=LAW[i],parent=int(PARENT[i]),age_s=float(AGE[i]),
                          history=HIST[i],trace_id=int(data['ids'][i]),menu_n=int(menu[i].sum()),
                          depth_mm=DEPTH[value] if value>=0 else None,status=state,
                          RMSE_N=float(z['actual'][i]) if value>=0 else None,
                          regret_own_N=float(z['regret'][i]) if z['safe'][i] else None))
    return summary,results,blocks


def csv_out(file,rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with file.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def analyze(data,params,parent):
    files = []
    reports = {}
    for sensor in SENSORS:
        r,folds = fit(data,sensor,params)
        ceiling,groups = oracle(data,r)
        check(ceiling['history']['comparable']==parent['comparable'] and
              ceiling['history']['common_changed']==parent['changed'],'B09 rank mismatch')
        summary,choices,blocks = outputs(data,r,sensor)
        chosen = OUT/(sensor+'-choices.csv')
        detail = OUT/(sensor+'-by_parent.csv')
        groups_path = OUT/(sensor+'-oracle.csv')
        array = OUT/(sensor+'-predictions.npz')
        full = OUT/(sensor+'-report.json')
        csv_out(chosen,choices)
        csv_out(detail,blocks)
        csv_out(groups_path,groups)
        np.savez_compressed(array,**r,truth=data['truth'],admissible=data['ok'],valid=data['valid'],
                            other=data['other'],active=data['active'],trace_id=data['ids'],
                            law=LAW,parent=PARENT,age_s=AGE,history=HIST,depth_mm=DEPTH,
                            methods=METHODS,labels=['rmse60_N','rmse100_N','peak_N'])
        with np.load(array,allow_pickle=False) as z:
            check(np.array_equal(z['pred'],r['pred'],equal_nan=True),'prediction roundtrip')
        admission = admissibility(data,r,np.ones(N,bool))
        per_law = {law:admissibility(data,r,LAW==law) for law in LAWS}
        peak = {}
        for m,name in enumerate(METHODS):
            ok = r['ready']
            diff = r['pred'][m,ok,:,2]-data['truth'][ok,:,2]
            peak[name] = dict(mae_N=mean(abs(diff).ravel()),max_error_N=float(abs(diff).max()) if diff.size else None,
                              truth='worst across three grids' if name!='calibrated_prior'
                              else 'finest-grid prior compared to actual worst across three grids')
        save(full,dict(sensor=sensor,folds=folds,admission=admission,by_law=per_law,oracle=ceiling,
                       peak=peak,criteria=PROTOCOL,scores=summary))
        files.extend((chosen,detail,groups_path,array,full))
        main = {}
        for mode in ('truth_age','truth_history','estimated','training_fixed'):
            for target in TARGET:
                k = mode+str(target)
                main[k] = {method:{key:s[key] for key in ('safe','invalid','refused','missing',
                     'regret_assigned_menu_N','regret_own_on_safe_N','cost_scenario_one_N','cost_scenario_two_N')}
                     for method,s in summary[k].items()}
        reports[sensor] = dict(admission=admission,oracle=ceiling,case_metrics=main,
                               folds_ready=sum(z['state']=='complete' for z in folds))
        print(sensor,admission,ceiling,flush=True)
    return reports,files


def main():
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','lease')
    OUT.mkdir(exist_ok=False,parents=True)
    try:
        rows,traces,params,origin,parent = load_source()
        data = parse(rows,traces)
        issued = dict(id=ID,source=head(),driver=sha(Path(__file__)),origin=origin,at=now(),
                      rules=PROTOCOL,planned=480,valid=int(data['valid'].sum()),
                      admissible=int(data['ok'].sum()),balanced_slots=int(data['active'].sum()*A),**FLAGS)
        save(OUT/'issued.json',issued)
        reports,files = analyze(data,params,parent)
        history = reports['main']['oracle']['history']
        reasons = []
        if not parent['robust']:
            reasons.append('No robust common-menu A/B optimal reversal across B09 grids.')
        if not history['above_inner_error']:
            reasons.append('No observed peak-only switch exceeds inner held-parent absolute error on both sides.')
        if reports['main']['folds_ready']<16:
            reasons.append('Incomplete parent coverage.')
        if not reasons:
            reasons.append('Candidate mechanism requires an independent material and sensor-error check.')
        result = dict(issued,ok=True,passed=False,complete_folds=reports['main']['folds_ready'],
                      analysis=reports,b09_robust=int(parent['robust']),expand_network=False,
                      decision='stop_hidden_normal_expansion' if not parent['robust'] and not history['above_inner_error']
                               else 'independent_review_only',
                      reasons=reasons,policy_updates=0,additional_B09_truth_integrations=0,
                      files={p.name:sha(p) for p in [OUT/'issued.json',*files]})
        save(OUT/'summary.json',result)
    except BaseException:
        save(OUT/'interruption.json',dict(id=ID,at=now(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise


if __name__=='__main__':
    main()
