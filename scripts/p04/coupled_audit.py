"""Replay only the archived initial coupled force QP. Never launch a controller or physics."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
from datetime import datetime, timezone, timedelta
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter_ns as clock
import hashlib
import json
import subprocess
import numpy as np
from scipy import sparse
from p04.native_minimax import solve_pair

ROOT = Path(__file__).resolve().parents[2]
REV = '4e3d65c4816557ffe9df441c21a4ab147d1cb6c3'
SOURCE = ROOT.parent/('MCP-RL-p04-'+REV[:12])/'work/p04/P2'
ID = 'P04-dev-C-audit'
N, NX, SIZE = 14, 180, 348
FIRST = slice(NX,NX+12)
LABELS = ('wait','go')
METHODS = ('wait_only','go_only','joint_half','joint_1_256','native_C','tight_wait','tight_go')
REPEAT = 25
TIGHT = dict(eps_abs=1.e-10,eps_rel=1.e-10,max_iter=60000)
RULES = dict(
    scope='Initial archived coupled QP only. No simulation, trajectory forecast, hardware or task ranking. '
          'Distinct arrays are counted once, repeated cards are listed as aliases. Identical linear and quadratic '
          'objectives omit a shared constant. All costs are on this original shifted scale.',
    native='OSQP 1.0.5 FP64, eps_abs=eps_rel=1e-6, max_iter=4000, polish, adaptive_rho every 50, '
           'termination every 25, x-only warm start inside C. Accept statuses 1/2 and check both original '
           'scenario row sets separately. Status 2 uses the native 10x tolerance. Also give strict ratios.',
    policies='wait_only and go_only optimize only their own QP. A separate diagnostic fixes the first force '
             'for the other scenario after removing any force infeasibility. Its latency is outside the single '
             'solver. joint_half and joint_1_256 give the weight on waiting, with both full constraint sets and '
             '12 shared first columns. native_C calls the original ten-step weight search. tight_wait and '
             'tight_go are higher accuracy standalone QPs with a corresponding recourse solve.',
    timing='One logical CPU, one warmup each, rotated method order. 25 cold runs per method. No file I/O, '
           'plant assembly, exact arithmetic or analyst checks in the timed selection call. Assembly/other '
           'includes sparse joint maps, mixture selection and Python overhead. Report recourse separately.',
    bounds='Real arithmetic on the exact rationals represented by the saved binary64 coefficients. '
           'Each accepted upper witness projects only the force variables into a common initial box/cone, '
           'then each scenario box/cone, and recomputes every state by exact triangular substitution. '
           'All original constraints and shared first force are checked exactly. Repaired costs are not raw '
           'optimizer scores. Lower bounds use the support function of the original box and the strong '
           'convexity correction ||Pz+q+A^T y||^2/(2m), with a verified Gershgorin lower bound m. '
           'Take the maximum of the two independent lower bounds. Tight means certified gap <=1e-6 '
           'in these shifted cost units. Floating displays of interval endpoints round outward.',
    timing_units='milliseconds. No speed result includes controller, observation, WBC or communication.')


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def read(p):
    return json.loads(p.read_bytes())


def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,sort_keys=True,allow_nan=False,
                              default=lambda x:x.tolist()),encoding='utf8')
    tmp.replace(p)


def rat(x):
    return F.from_float(float(x))


def rounded(x,upper):
    value = float(x)
    if (upper and rat(value)<x) or (not upper and rat(value)>x):
        value = float(np.nextafter(value,np.inf if upper else -np.inf))
    return value


def sparse_rows(M):
    C=M.tocsr(copy=True)
    C.sum_duplicates()
    return [tuple((int(C.indices[k]),rat(C.data[k])) for k in range(C.indptr[i],C.indptr[i+1]))
            for i in range(C.shape[0])]


def dot(row,z):
    return sum((v*z[i] for i,v in row),F(0))


class Exact:
    """Verified original-row upper witness and Lagrangian lower bound for one scenario."""
    def __init__(self,source,mu):
        P,q,A,l,h=source
        check(P.shape==(SIZE,SIZE) and A.shape==(572,SIZE) and (P!=P.T).nnz==0,'matrix shape/symmetry')
        self.P,self.A=sparse_rows(P),sparse_rows(A)
        self.q=list(map(rat,q))
        self.l=[rat(v) if np.isfinite(v) else None for v in l]
        self.h=[rat(v) if np.isfinite(v) else None for v in h]
        check(np.all(l<=h) and not np.isposinf(l).any() and not np.isneginf(h).any(),'empty bounds')
        self.m=min(sum((v if i==j else -abs(v)) for j,v in row) for i,row in enumerate(self.P))
        check(self.m>0,'strict convexity unverified')
        self.mu=rat(mu)
        self.dyn=list(range(12))+[12+40*i+j for i in range(N) for j in range(12)]
        self.box=[40+40*i+j for i in range(N) for j in range(12)]
        for i,k in enumerate(self.dyn):
            check(self.l[k] is not None and self.l[k]==self.h[k] and dict(self.A[k]).get(i)==1
                  and all(j<=i or j>=NX or v==0 for j,v in self.A[k]),'state triangular form')
        for j,k in enumerate(self.box):
            check([(a,b) for a,b in self.A[k] if b]!=[] and
                  [(a,b) for a,b in self.A[k] if b]==[(NX+j,F(1))],'force identity')

    def project(self,z,common=None):
        forces=[]
        for j in range(0,SIZE-NX,3):
            k=self.box[j+2]
            lower,upper=self.l[k],self.h[k]
            if j<12 and common is not None:
                lower=max(lower,common.l[k])
                upper=min((v for v in (upper,common.h[k]) if v is not None),default=None)
            f=max(lower,rat(z[NX+j+2]))
            if upper is not None:
                f=min(upper,f)
            cap=self.mu*f
            forces += [min(cap,max(-cap,rat(z[NX+j+i]))) for i in (0,1)] + [f]
        return forces

    def reconstruct(self,forces):
        z=[F(0)]*NX+list(forces)
        for j,k in enumerate(self.dyn):
            z[j]=self.l[k]-dot(self.A[k],z)
        for i,row in enumerate(self.A):
            v=dot(row,z)
            check((self.l[i] is None or self.l[i]<=v) and (self.h[i] is None or v<=self.h[i]),
                  'infeasible exact witness row '+str(i))
        return z,self.cost(z)

    def cost(self,z):
        return sum((dot(row,z)/2+self.q[i])*z[i] for i,row in enumerate(self.P))

    def lower(self,primal,dual):
        # The gradient correction is valid for any finite z and any sign-compatible dual vector.
        z=list(map(rat,primal))
        grad=[dot(row,z)+self.q[i] for i,row in enumerate(self.P)]
        L=self.cost(z)
        for i,row in enumerate(self.A):
            y=rat(dual[i])
            bound=self.h[i] if y>0 else self.l[i]
            if bound is None or not y:
                continue
            L+=y*(dot(row,z)-bound)
            for j,a in row:
                grad[j]+=a*y
        correction=sum(v*v for v in grad)/(2*self.m)
        return L-correction,correction


def certify(exact,z,anchor=0):
    forces=[e.project(x) for e,x in zip(exact,z)]
    common=exact[anchor].project(z[anchor],exact[1-anchor])[:12]
    values=[]
    delta=[]
    for i,e in enumerate(exact):
        forces[i][:12]=common
        x,value=e.reconstruct(forces[i])
        values.append(value)
        delta.append(float(np.max(np.abs(np.asarray(x[NX:],float)-z[i][NX:]))))
    return dict(feasible_cost_upper=[rounded(v,True) for v in values],witness_first_N=list(map(float,common)),
                force_repair_inf_N=delta,exact_rows_per_scenario=572),max(values)


def inspect(source,z,status,cfg):
    P,q,A,l,h=source
    check(np.isfinite(z).all(),'nonfinite solver result')
    v=A@z
    target=np.clip(v,l,h)
    tol=cfg['eps_abs']+cfg['eps_rel']*max(abs(v).max(),abs(target).max())
    maximum=float(np.max(abs(v-target)))
    factor=10 if status==2 else 1
    return dict(cost=float((.5*(P@z)+q)@z),first_N=z[FIRST].tolist(),
                original_row_inf=maximum,max_row=int(np.argmax(abs(v-target))),strict_tolerance=float(tol),
                strict_ratio=float(maximum/tol),native_ratio=float(maximum/tol/factor),
                accepted=bool(status in (1,2) and maximum<=tol*factor))


class Rejected(RuntimeError):
    pass


class Native:
    """Same setup as s1_w54_f_r52_backend.FController._solve, with local timing only."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.trace=[]
        self.dual=None

    def __call__(self,P,q,A,l,h,warm=None):
        import osqp
        start=clock()
        s=osqp.OSQP()
        s.setup(P=sparse.triu(sparse.csc_matrix(P),format='csc'),q=q,A=sparse.csc_matrix(A),
                l=l,u=h,verbose=False,eps_abs=self.cfg['eps_abs'],eps_rel=self.cfg['eps_rel'],
                max_iter=self.cfg['max_iter'],polishing=True,adaptive_rho=True,
                adaptive_rho_interval=50,check_termination=25,warm_starting=True)
        if warm is not None:
            s.warm_start(x=warm)
        setup=clock()
        result=s.solve(raise_error=False)
        end=clock()
        info=result.info
        row=dict(status=str(info.status),status_val=int(info.status_val),iterations=int(info.iter),
                 primal_residual=float(info.prim_res),dual_residual=float(info.dual_res),
                 setup_ms=(setup-start)*1.e-6,solve_ms=(end-setup)*1.e-6,
                 internal_setup_ms=float(info.setup_time)*1.e3,internal_solve_ms=float(info.solve_time)*1.e3,
                 polish_ms=float(info.polish_time)*1.e3,polish_status=int(info.status_polish))
        self.trace.append(row)
        if row['status_val'] not in (1,2):
            raise Rejected(row['status'])
        self.dual=result.y
        return result.x,row


def maps():
    idx=np.arange(SIZE)
    left=sparse.eye(SIZE,2*SIZE-12,format='csc')
    ids=np.r_[SIZE+idx[:NX],idx[FIRST],SIZE+idx[NX+12:]-12]
    right=sparse.csc_matrix((np.ones(SIZE),(idx,ids)),shape=left.shape)
    return left,right


def fixed_mix(pair,weight,solver):
    left,right=maps()
    (P,q,A,l,h),(B,r,D,u,v)=pair
    ma=sparse.vstack((A@left,D@right),format='csc')
    p1,p2=left.T@P@left,right.T@B@right
    q1,q2=left.T@q,right.T@r
    z,stat=solver(weight*p1+(1-weight)*p2,weight*q1+(1-weight)*q2,ma,np.r_[l,u],np.r_[h,v])
    return [left@z,right@z],stat


def single_recourse(other,first,cfg):
    P,q,A,l,h=other
    E=sparse.eye(SIZE,format='csr')[FIRST]
    solver=Native(cfg)
    x,stats=solver(P,q,sparse.vstack((A,E),format='csc'),np.r_[l,first],np.r_[h,first])
    return x,stats


def trial(name,pair,exact,cfg):
    tight=name.startswith('tight_')
    settings=TIGHT if tight else cfg
    solver=Native(settings)
    index=None
    details={}
    start=clock()
    if name=='native_C':
        x,y,stat,details=solve_pair(*pair,N,solver,cfg)
        z=[x,y]
    elif name.startswith('joint_'):
        weight=.5 if name=='joint_half' else 1/256
        z,stat=fixed_mix(pair,weight,solver)
        details=dict(weight_hold=weight)
    else:
        index=0 if 'wait' in name else 1
        z=[None,None]
        z[index],stat=solver(*pair[index])
    elapsed=(clock()-start)*1.e-6
    decomposed={key:sum(v[key] for v in solver.trace) for key in
                ('setup_ms','solve_ms','internal_setup_ms','internal_solve_ms','polish_ms')}
    timed=dict(decomposed,selection_ms=elapsed,
               assembly_other_ms=elapsed-decomposed['setup_ms']-decomposed['solve_ms'])
    statuses=[stat['status_val']]*2
    if index is not None:
        # This extra solve scores a single-sided decision. It never feeds the selected first force.
        target=np.array(exact[index].project(z[index],exact[1-index])[:12],dtype=float)
        begin=clock()
        z[1-index],extra=single_recourse(pair[1-index],target,settings)
        timed['recourse_ms']=(clock()-begin)*1.e-6
        statuses[1-index]=extra['status_val']
        details.update(selected=LABELS[index],recourse=extra,
                       recourse_first_error_N=float(abs(z[1-index][FIRST]-target).max()),
                       fixed_target_projection_N=float(abs(z[index][FIRST]-target).max()))
    sides=[inspect(s,x,c,cfg) for s,x,c in zip(pair,z,statuses)]
    if tight:
        details['tight_rows']=[inspect(s,x,c,TIGHT) for s,x,c in zip(pair,z,statuses)]
    if index is None:
        check(np.array_equal(z[0][FIRST],z[1][FIRST]),'shared force mismatch')
    row=dict(sides=dict(zip(LABELS,sides)),both_original_rows_accepted=all(v['accepted'] for v in sides),
             first_difference_before_repair_N=float(abs(z[0][FIRST]-z[1][FIRST]).max()),
             raw_worst=max(v['cost'] for v in sides),native_trace=solver.trace,details=details)
    return row,z,solver.dual,index,timed


def timing_summary(rows):
    if not rows:
        return {}
    def stats(values):
        x=np.asarray(values)
        p=np.percentile(x,[50,95,99,100])
        return dict(n=len(x),median=p[0],p95=p[1],p99=p[2],maximum=p[3],
                    over_2ms=int((x>2).sum()),over_20ms=int((x>20).sum()))
    return {k:stats([r[k] for r in rows]) for k in rows[0]}


def fraction_text(v):
    return str(v.numerator)+'/'+str(v.denominator)


def compare(pair,cfg,mu,selected,cert,out,number):
    exact=[Exact(x,mu) for x in pair]
    check((pair[0][0]!=pair[1][0]).nnz==0 and np.array_equal(pair[0][1],pair[1][1]),
          'different scenario objectives')
    chosen=cert['trace'][cert['used']]
    saved=[inspect(s,z,chosen[-1],cfg) for s,z in zip(pair,selected)]
    check(np.array_equal(selected[0][FIRST],selected[1][FIRST]) and
          all(v['accepted'] and abs(v['cost']-chosen[i+1])<1.e-8 and
              abs(v['native_ratio']-chosen[i+4])<1.e-6 for i,v in enumerate(saved)),'selected record mismatch')
    baseline=dict(sides=dict(zip(LABELS,saved)),selected_weight=chosen[0],
                  recorded_elapsed_ms=cert['elapsed_s']*1.e3,mixture_gap=chosen[3],
                  raw_worst=max(v['cost'] for v in saved),both_original_rows_accepted=True)
    records={'saved_C':baseline}
    vectors={'saved_C':(selected,None,None)}
    costs={k:[] for k in METHODS}
    loops={k:[] for k in METHODS}
    rejected={k:[] for k in METHODS}
    for turn in range(-1,REPEAT):
        start=(turn+1)%len(METHODS)
        for name in METHODS[start:]+METHODS[:start]:
            try:
                row,z,dual,index,timed=trial(name,pair,exact,cfg)
            except Rejected as err:
                rejected[name].append([turn,str(err)])
                continue
            if turn<0:
                continue
            if name not in records:
                records[name]=row
                vectors[name]=(z,dual,index)
            f0=z[index or 0][FIRST]
            exemplar=vectors[name][0][index or 0][FIRST]
            costs[name].append((row['raw_worst'],float(abs(f0-exemplar).max()),row['both_original_rows_accepted']))
            loops[name].append(timed)
    diagnostics={}
    for name in METHODS:
        diagnostics[name]=dict(rejected=rejected[name],timing=timing_summary(loops[name]))
        if costs[name]:
            vals=np.array(costs[name])
            diagnostics[name].update(raw_worst_range=[vals[:,0].min(),vals[:,0].max()],
                                     repeat_first_max_N=vals[:,1].max(),
                                     accepted_repeats=int(vals[:,2].sum()))
    lower={}
    upper={}
    exact_values={}
    raw={}
    for name,(z,dual,index) in vectors.items():
        row=records[name]
        witness,upper[name]=certify(exact,z,index or 0)
        row.update(witness=witness)
        raw[name+'_wait'],raw[name+'_go']=z
        exact_values[name]={'upper':fraction_text(upper[name])}
        if index is not None:
            lb,penalty=exact[index].lower(z[index],dual)
            lower[name]=lb
            row.update(single_dual_lower=rounded(lb,False),stationarity_penalty=rounded(penalty,True))
            raw[name+'_dual']=dual
            exact_values[name].update(lower=fraction_text(lb))
        row.update(first_delta_vs_saved_C_N=float(abs(z[index or 0][FIRST]-selected[0][FIRST]).max()))
    check(lower,'no independent lower bound')
    low_key=max(lower,key=lower.get)
    high_key=min(upper,key=upper.get)
    low,high=lower[low_key],upper[high_key]
    check(low<=high,'inverted minimax interval')
    ref=np.asarray(records[high_key]['witness']['witness_first_N'])
    for name,row in records.items():
        delta=np.asarray(row['witness']['witness_first_N'])-ref
        row.update(raw_minus_lower=row['raw_worst']-float(low),
                   repaired_gap_upper=rounded(upper[name]-low,True),
                   repaired_excess_lower=rounded(upper[name]-high,False),
                   witness_first_inf_vs_best_N=float(abs(delta).max()),
                   witness_first_l2_vs_best_N=float(np.linalg.norm(delta)))
    if 'native_C' in records:
        replay=records['native_C']
        replay.update(exact_saved_primal_replay=all(np.array_equal(a,b) for a,b in
                      zip(vectors['native_C'][0],selected)),
                      selected_weight=replay['details']['trace'][replay['details']['used']][0],
                      same_selected_index=bool(replay['details']['used']==cert['used']))
    gap=high-low
    bounds=dict(lower=rounded(low,False),upper=rounded(high,True),lower_method=low_key,upper_method=high_key,
                width_upper=rounded(gap,True),certified_1e_6=gap<=F(1,10**6),
                min_curvature_lower=rounded(min(e.m for e in exact),False),
                status='tight interval' if gap<=F(1,10**6) else 'approximate only',
                tight_go_sufficient='tight_go' in upper and upper['tight_go']-low<=F(1,10**6))
    witness=out/f'witness-{number:02d}.npz'
    numbers=out/f'rationals-{number:02d}.json'
    np.savez_compressed(witness,**raw)
    save(numbers,exact_values)
    return dict(bounds=bounds,measurements=diagnostics,methods=records,certificate=cert,
                evidence={f.name:sha(f) for f in (witness,numbers)})


def load(path):
    folder=path/'w55-f'
    def stem(label):
        return str(folder/('p04-first-'+label))
    def problem(label):
        key=stem(label)
        P=sparse.load_npz(key+'-P.npz')
        A=sparse.load_npz(key+'-A.npz')
        with np.load(key+'.npz',allow_pickle=False) as data:
            return P,data['q'],A,data['lower'],data['upper']
    pair=[problem(k) for k in LABELS]
    with np.load(stem('selected')+'.npz',allow_pickle=False) as data:
        selected=[data[k] for k in LABELS]
    cfg=read(folder/'manifest.json')['config']
    qp=cfg['qp']
    check(cfg['mpc']['intervals']==N and qp['eps_abs']==qp['eps_rel']==1.e-6
          and qp['max_iter']==4000 and qp['polishing'] and qp['adaptive_rho_interval']==50,'changed solver')
    first=read(path/'certificates.json')['rows'][0]
    with np.load(path/'coupled.npz',allow_pickle=False) as data:
        check(data['ticks'][0]==first['tick'] and
              all(np.array_equal(data[k][0].reshape(-1),z[NX:]) for k,z in
                  zip(('hold_force','go_force'),selected)),'archived first horizon')
    return pair,qp,cfg['force_pyramid_slope'],selected,first


def inventory():
    found=[]
    pending=[]
    for parent in sorted(SOURCE.glob('parent-*')):
        status=read(parent/'status.json')
        for card in sorted(status['spec']['cards']):
            name=card+'-shared_control_two_outcomes'
            path=parent/name
            label=parent.name+'/'+name
            entry=status['rows'].get(name)
            if not entry or not (path/'result.json').is_file():
                pending.append(dict(branch=label,reason='not closed at inventory'))
                continue
            result=read(path/'result.json')
            if not result.get('coupled_solves') or not (path/'certificates.json').exists():
                pending.append(dict(branch=label,reason='no coupled record'))
                continue
            files=sorted((path/'w55-f').glob('p04-first*.npz'))
            check(len(files)==7,'missing QP inputs')
            fingerprint={f.name:sha(f) for f in files}
            par=read(parent/'parent.json')
            identity=read(path/'identity.json')
            check(identity['code']==REV and identity['contract']=='P04-dev-P2'
                  and result['arm']=='shared_control_two_outcomes' and result['duration']==card
                  and result['parent_sha256']==sha(parent/'parent.json')
                  and entry['clock_sha256']==result['clock_sha256']==sha(path/'signals.npz'),'source identity')
            found.append(dict(branch=label,trajectory_complete=result['completed'],
                              entry_each_tick=par['pre200_moving'],result_sha=sha(path/'result.json'),
                              parent_sha=result['parent_sha256'],signals_sha=result['clock_sha256'],
                              coupled_sha=sha(path/'coupled.npz'),certificates_sha=sha(path/'certificates.json'),
                              manifest_sha=sha(path/'w55-f/manifest.json'),files=fingerprint))
    return found,pending


def run():
    import osqp
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'W61 lease')
    allowed=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{allowed[0]})
    check(osqp.__version__=='1.0.5','unexpected solver')
    out=ROOT/'work/p04'/ID
    out.mkdir(exist_ok=False,parents=True)
    found,pending=inventory()
    check(found,'no closed C branch with first QP')
    meta=dict(id=ID,started=now(),source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              simulation_source=REV,path=str(SOURCE),registered=found,excluded=pending,scope=RULES,
              granted_cpus=allowed,selected_cpu=allowed[0],osqp=osqp.__version__,repetitions=REPEAT,
              precision=TIGHT,driver_sha=sha(Path(__file__)),new_physics=0,updates=0,offline=True)
    save(out/'issued.json',meta)
    results=[]
    fingerprints={}
    for info in found:
        label=info['branch']
        pair,qp,mu,selected,cert=load(SOURCE/label)
        key=tuple(sorted(info['files'].items()))+(mu,)
        if key in fingerprints:
            results[fingerprints[key]]['sources'].append(label)
            continue
        idx=len(results)
        fingerprints[key]=idx
        summary=compare(pair,qp,mu,selected,cert,out,idx)
        summary.update(sources=[label],qp=qp,force_pyramid_slope=mu)
        results.append(summary)
        print(label,summary['bounds'],flush=True)
    save(out/'summary.json',dict(meta,ok=True,finished=now(),distinct=len(results),reports=results))
    save(out/'receipt.json',dict(id=ID,source=meta['source'],offline=True,proof=str(out/'summary.json'),
                                 sha256=sha(out/'summary.json')))


if __name__=='__main__':
    run()
