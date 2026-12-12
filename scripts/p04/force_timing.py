"""Batch-one CPU replay of frozen Go2 estimators, timed from sensor row to support flags."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
from pathlib import Path
import platform
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from p04.force_job import ROOT, parent, job, head, g
from p02x.storage import now
from force_data import DIM, FIRST, HISTORY, COLUMNS, cache_rows, require, read, save, sha
from force_model import deterministic, load_network, predict
from force_score import ref_prediction

COUNT, WARMUP = 512, 64
STAGES = ('features','estimator','host_io','threshold','end_to_end')
RULES = dict(
    units='microseconds. Durations are monotonic host wall time, with instrumentation included. No overhead subtraction.',
    sample='22 R2 short/long edge branches. Same 512 consecutive ticks per branch and method. '
           'Window begins 64 ticks before release unless shortened follow-up shifts it earlier. '
           'Branch history begins at original tick 0. 64 warm-up calls before each window. '
           'First method rotates by branch. One CPU logical processor, one thread, batch one.',
    input='At decision k, consume positions, rates and body gyro from k-1, commanded target from k-2. '
          'Build the rolling 9x39 observation from trajectory columns. Stream orientation from the origin for PD. '
          'Only privileged_grf1 reads the preceding measured force. No ground truth in other timed calls.',
    features='Read raw channels and maintain input window. Residual methods include causal gyro integration and '
             'single-knee PD estimate here. Pure PD references execute those operations in estimator.',
    estimator='Learned methods time ForceNet.forward on prepared CPU tensors including normalization and quantile '
              'decoding. PD methods time their analytic estimator. Privileged reference only copies delayed force.',
    host_io='Wrap numpy inputs in CPU tensors, materialize four-foot quantiles and sigmoid probabilities as numpy, '
            'select median. Reference methods materialize the four-foot output. No disk or device transport.',
    threshold='Primary median threshold, 21 consecutive qualifying ticks per foot. Return both diagonal support '
              'flags and all-foot flag. This generic online readout has no event labels or knowledge of release.',
    end_to_end='Feature start through support flags, inclusive of timers. Excludes loading, setup, validation, '
               'file writes, controller solve, physical sensing, communication and scheduling outside the call. '
               'Offline CPU timing only. A 2 ms comparison does not certify a hardware deadline.',
    agreement='Compare every timed median to the frozen batch scorer. Record threshold and support disagreements. '
              'Batch and single matrix multiplication can round differently near thresholds.')


class Stream:
    """State belongs to one method and one branch. No observation survives a branch boundary."""
    def __init__(self, method, threshold):
        self.method = method
        self.threshold = threshold
        self.needs_pd = method in ('residual','residual_now','pd1','pd9')
        self.learned = method in g.LEARNED
        self.rotation = np.eye(3)
        self.previous_gyro = None
        self.window = np.zeros((HISTORY,DIM), dtype=np.float32)
        self.prior = np.zeros(4, dtype=np.float32)
        self.average = np.zeros((HISTORY,4))
        self.counter = np.zeros(4, dtype=np.int32)

    def features(self, raw, k):
        # State at row k-1, last executed command at k-2. All columns outside these views are excluded.
        row = raw[k-1]
        q, v, gyro = row[8:20], row[26:38], row[23:26]
        u = raw[k-2,38:50]
        if self.learned:
            self.window[:-1] = self.window[1:]
            last = self.window[-1]
            last[:12], last[12:24], last[24:36], last[36:] = q, v, u, gyro
        if self.needs_pd and self.learned:
            self.prior[:] = self.pd(q,v,u,gyro)
        return q,v,u,gyro

    def pd(self,q,v,u,gyro):
        # Match force_data.sensor_history, including the raw-to-double conversion before integration.
        gyro = gyro.astype(float)
        rotation = Rotation.from_rotvec(.002*(.45*self.previous_gyro+.55*gyro)).as_matrix()
        self.rotation = self.rotation @ rotation
        self.previous_gyro = gyro
        a,b,c = q.astype(float).reshape(4,3).T
        dx = -.213*np.cos(b+c)+.002*np.sin(b+c)
        dz = .213*np.sin(b+c)+.002*np.cos(b+c)
        jac = np.stack((dx,-np.sin(a)*dz,np.cos(a)*dz),axis=1)
        jz = np.einsum('i,ki->k',self.rotation[2],jac)
        tau = np.clip(60*(u[2::3].astype(float)-c)-5*v[2::3].astype(float),-45.43,45.43)
        result = np.maximum(0., -jz*tau/(jz**2+.02**2))
        if self.method=='pd9':
            self.average[:-1] = self.average[1:]
            self.average[-1] = result
            result = self.average.mean(0)
        return result

    def initialize(self,raw,until):
        self.previous_gyro = raw[0,23:26].astype(float)
        if self.needs_pd:
            for k in range(2,until):
                obs = self.features(raw,k)
                if not self.learned:
                    self.pd(*obs)
        elif self.learned:
            for k in range(until-HISTORY,until):
                self.features(raw,k)

    def step(self, raw, k, net, privileged=None):
        clock = time.perf_counter_ns
        t0 = clock()
        obs = self.features(raw,k) if privileged is None else None
        t1 = clock()
        if self.learned:
            features = torch.from_numpy(self.window[None])
            prior = torch.from_numpy(self.prior[None])
        t2 = clock()
        if self.learned:
            quantiles, logits = net(features,prior)
        elif self.needs_pd:
            analytic = self.pd(*obs)
        else:
            analytic = privileged[k-1].copy()
        t3 = clock()
        if self.learned:
            result = torch.cat((quantiles,logits.sigmoid()),2).numpy()[0]
            median = result[:,1].copy()
        else:
            median = analytic.astype(np.float32,copy=False)
        t4 = clock()
        self.counter[:] = (self.counter+1)*(median>=self.threshold)
        held = self.counter>=21
        flags = (held[0]&held[3],held[1]&held[2],held.all())
        t5 = clock()
        return (t1-t0,t3-t2,(t2-t1)+(t4-t3),t5-t4,t5-t0),median,flags


def stats(ns):
    v = np.asarray(ns,dtype=float).ravel()/1000.
    p = np.percentile(v,[50,95,99,100])
    return dict(n=len(v), median_us=p[0], p95_us=p[1], p99_us=p[2], max_us=p[3],
                over_2ms=int((v>2000.).sum()), fraction_over_2ms=float((v>2000.).mean()))


def benchmark(method, net, raw, z, start, threshold):
    begin, end = start-WARMUP, start+COUNT
    require(begin>=FIRST and end<=len(raw), 'timing window')
    stream = Stream(method,threshold)
    stream.initialize(raw,begin)
    measured = np.empty((COUNT,len(STAGES)),dtype=np.int64)
    force = np.empty((COUNT,4),dtype=np.float32)
    flags = np.empty((COUNT,3),dtype=bool)
    privileged = z['y'] if method=='privileged_grf1' else None
    for k in range(begin,end):
        durations, median, signal = stream.step(raw,k,net,privileged)
        if k>=start:
            i = k-start
            measured[i], force[i], flags[i] = durations, median, signal
    require(np.array_equal(measured[:,:4].sum(1), measured[:,4]),'timing accounting')
    if stream.learned:
        require(np.array_equal(stream.window,z['x'][end-1-HISTORY:end-1]), 'wrong input lag')
        output = predict(net,z['x'],z['pd'],'cpu')
    else:
        output = ref_prediction(z,method)
    reference = output[start:end,:,1]
    ref_high = output[start-20:end,:,1]>=threshold
    sustained = np.lib.stride_tricks.sliding_window_view(ref_high,21,axis=0).all(2)
    target = np.column_stack((sustained[:,0]&sustained[:,3],sustained[:,1]&sustained[:,2],sustained.all(1)))
    error = np.abs(reference-force)
    require(np.isfinite(force).all() and np.allclose(reference,force,atol=1.e-3,rtol=1.e-5),
            'stream and batch median differ '+method+' '+str(error.max()))
    agreement = dict(max_abs_N=float(error.max()),
                     different_load_labels=int(((reference>=threshold)!=(force>=threshold)).sum()),
                     different_support_flags=int((target!=flags).sum()))
    return measured,agreement


def verify_job(tag, proof):
    folder = parent(tag)
    receipt = read(folder/'receipt.json')
    require(receipt['id']==job(tag) and receipt['offline'] and Path(receipt['proof'])==folder/proof
            and receipt['sha256']==sha(folder/proof),'receipt '+tag)
    return folder


def devices():
    assigned = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{assigned[0]})
    torch.set_num_interop_threads(1)
    deterministic(0,'cpu')
    require(torch.get_num_threads()==torch.get_num_interop_threads()==1,'single thread')
    info = Path('/proc/cpuinfo').read_text().splitlines()
    cpu = next((line.split(':',1)[1].strip() for line in info if line.startswith('model name')),None)
    return dict(cpu=cpu, granted=assigned, pinned=sorted(os.sched_getaffinity(0)), intraop=1, interop=1,
                python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                clock=time.get_clock_info('perf_counter').implementation, load_start=os.getloadavg())


@torch.inference_mode()
def run():
    require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','W61 lease')
    machine = devices()
    cache = verify_job('prepare','cache/manifest.json')/'cache'
    out = ROOT/'work/p04'/job('timing')
    manifest = sha(cache/'manifest.json')
    methods = []
    bindings = {}
    for method,seed in g.commands():
        name = g.location(out,method,seed).name
        dest = verify_job(name,name+'/scores.json')/name
        record = g.verify(cache,dest,method,seed)
        net = None
        if method in g.LEARNED:
            net,w = load_network(dest/'weights.pt','cpu')
            require(w['method']==method and w['seed']==seed and w['manifest']==manifest,'checkpoint')
        methods.append((name,method,net))
        bindings[name] = dict(score_sha=sha(dest/'scores.json'),weight_sha=record.get('weight_sha'))
    require(len(methods)==15,'configuration count')
    out.mkdir(parents=True,exist_ok=False)
    meta = dict(id=out.name,source=head(),driver_sha=sha(Path(__file__)), started=now(), offline=True,
                manifest=manifest, machine=machine, rules=RULES, bindings=bindings,
                updates=0,new_physics=0,batch=1,wall_deadline=None, stages=list(STAGES))
    save(out/'issued.json',meta)
    branches = []
    samples = {name:[] for name in bindings}
    agreements = {name:[] for name in bindings}
    for row,z in cache_rows(cache,{'stress'}):
        if row['branch'] not in ('short-edge','long-edge'):
            continue
        path = Path(row['source'])/'trajectory.npz'
        require(sha(path)==row['trajectory'],'raw input')
        with np.load(path,allow_pickle=False) as data:
            require(str(data['fields'])==COLUMNS,'control columns')
            raw = data['control']
        require(raw.shape==(row['n'],111),'control shape')
        start = min(row['release']-64,len(raw)-COUNT)
        rotate = len(branches)%len(methods)
        order = methods[rotate:]+methods[:rotate]
        item = {k:row[k] for k in ('parent','branch','trajectory','release','n','threshold')}
        item.update(first_tick=start,first_relative_ms=2*(start-row['release']),order=[a for a,_,_ in order])
        for name,method,net in order:
            elapsed,agreement = benchmark(method,net,raw,z,start,row['threshold'])
            samples[name].append(elapsed)
            agreements[name].append(agreement)
        branches.append(item)
        print(item['parent'],item['branch'],len(branches),flush=True)
    require(len(branches)==22 and len({r['parent'] for r in branches})==11,'edge coverage')
    result = {}
    for name,rows in samples.items():
        saved = samples[name] = np.stack(rows)
        compared = agreements[name]
        result[name] = dict(stages={stage:stats(saved[:,:,i]) for i,stage in enumerate(STAGES)},
                            max_abs_N=max(a['max_abs_N'] for a in compared),
                            load_disagreement=sum(a['different_load_labels'] for a in compared),
                            support_disagreement=sum(a['different_support_flags'] for a in compared),
                            foot_ticks=len(rows)*COUNT*4, support_flags=len(rows)*COUNT*3)
    with (out/'timing_ns.npz').open('xb') as f:
        np.savez_compressed(f,**samples)
    save(out/'summary.json',dict(meta,ok=True,finished=now(),load_end=os.getloadavg(),branches=branches,
                               methods=result,agreement_by_branch=agreements,samples_sha=sha(out/'timing_ns.npz')))
    save(out/'receipt.json',dict(id=out.name,source=meta['source'],proof=str(out/'summary.json'),
                                 sha256=sha(out/'summary.json'),offline=True))


if __name__=='__main__':
    run()
