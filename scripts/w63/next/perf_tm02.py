"""Compare the original CPU ReferenceColumns and FP64 GPU on measured TM02 packets.

Build with /usr/local/cuda-12.8/bin/nvcc -O3 -std=c++17 -arch=sm_120 --fmad=false
-shared -Xcompiler=-fPIC scripts/w63/next/perf_tm02.cu -o work/next/perf_tm02.so
Run python -m w63.next.perf_tm02 JOBS DEST.json with PYTHONPATH=src:scripts.
"""
from pathlib import Path
from time import perf_counter
import ctypes as ct
import json
import sys
import numpy as np
import torch

from s1_w55_c_data import geometry
from tm02.s1_material import ReferenceColumns
from w63.materials import parameters, identity
from w63.next.material_views import read, sha
from w63.next.perf_batch import stats

DT=.0002
NATIVE=Path('docs/research/20261210-s1-native/rv3-native.json')
LIB=Path('work/next/perf_tm02.so')
# Physical equivalence is stricter than the single-cell constitutive criterion
# summed over 0.001 m² with a 25 kPa/MPa scale. Contact masks must be identical.
LIMITS=dict(state=1e-8,force_N=1e-6,residual_MPa=1e-8,principal_strain=.02)


def specimens(jobs):
    for b in read(NATIVE)['branches']:
        if b['mode']!=0:
            continue
        base=jobs/b['id']
        material=read(base/'split.json')['material']
        src=base/(b['history']+'-0')
        p=src/'material-0001.npz'
        with np.load(p) as raw:
            foot=raw['foot'];cells=raw['cells']
        t=np.rint(foot[:,1]/DT).astype(int)
        tc=np.rint(cells[:,0]/DT).astype(int)
        hit=b['first_overlap_tick']
        key=sha(p)
        law=ReferenceColumns(parameters(material))
        packed=np.concatenate([np.asarray(x).ravel() for x in
             (law.ce,law.co,law.v,law.free_map,law.mixed_map,law.a,law.o)])
        for shift in (-20,0,20,100):
            end=((hit+9)//10)*10+shift*5
            prior=cells[tc==end-10]
            dest=cells[tc==end]
            select=(t>end-10)&(t<=end)
            f=foot[select]
            assert len(f)==10 and np.array_equal(t[select],np.arange(end-9,end+1))
            assert len(prior)>0 and np.array_equal(prior[:,1:3],dest[:len(prior),1:3])
            state=np.zeros((len(dest),6))
            state[:len(prior)]=prior[:,3:9]
            normal,area,owner=geometry(f[:,6:18].reshape(-1,4,3),dest[:,1:3].astype(int))
            yield dict(name=b['id'],history=b['history'],shift_ms=shift,tick=end,
                 source_sha256=key,material_sha256=identity(material),law=law,packed=packed,
                 state=state,normal=normal,area=area,owner=owner,vel=f[:,18:30].reshape(-1,4,3),
                 stored_F=f[:,30:42].reshape(-1,4,3),stored_state=dest[:,3:9],
                 stored_loaded=dest[:,9].astype(bool),new_cells=len(dest)-len(prior))


def cpu(row):
    law=row['law']
    state=row['state'].copy()
    n=len(state)
    metrics=np.zeros((10,n,3))
    for j,norm in enumerate(row['normal']):
        e,q=state[:,:2],state[:,2:4]
        ef,qf,sf,err=law.step(e,q,np.zeros(n),DT,np.zeros(n,bool))
        ii=np.flatnonzero(norm<=ef[:,0])
        if ii.size:
            ec,qc,sc,rc=law.step(e[ii],q[ii],norm[ii],DT,np.ones(len(ii),bool))
            selected=sc[:,0]<0
            active=ii[selected]
            ef[active],qf[active],sf[active]=ec[selected],qc[selected],sc[selected]
            metrics[j,active,0]=-sf[active,0]*1e6*.025*row['area'][j,active]
            err[ii]=np.maximum(err[ii],rc)
        metrics[j,:,1]=err
        metrics[j,:,2]=np.max(abs(ef),axis=1)
        state=np.column_stack([ef,qf,sf])
    return state,metrics


def grf(row,metrics):
    f=np.zeros((10,4,3))
    i,k=np.where(metrics[:,:,0]>0)
    leg=row['owner'][i,k]
    assert (leg>=0).all()
    np.add.at(f[:,:,2],(i,leg),metrics[i,k,0])
    vel=row['vel'][:,:,:2]
    f[:,:,:2]=-.5*f[:,:,2:]*vel/np.sqrt((vel**2).sum(2,keepdims=True)+.01**2)
    return f


class GPU:
    def __init__(self):
        self.library=ct.CDLL(str(LIB))
        self.run=self.library.w63_tm02
        self.run.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]+7*[ct.c_void_p]
        self.device=torch.device('cuda')

    def __call__(self,rows):
        t0=perf_counter()
        width=len(rows)
        sizes=np.asarray([len(r['state']) for r in rows],dtype=np.int32)
        offsets=np.r_[np.int32(0),np.cumsum(sizes,dtype=np.int32)]
        n=int(offsets[-1])
        threads=int(((sizes.max()+31)//32)*32)
        if threads>1024:
            raise OverflowError('More than one block of columns in an environment')
        data=[np.stack([p['packed'] for p in rows]), offsets,
              np.concatenate([p['normal'] for p in rows],1),
              np.concatenate([p['area'] for p in rows],1),
              np.concatenate([p['state'] for p in rows],0)]
        assembled=perf_counter()
        gpu=[torch.as_tensor(x,device=self.device) for x in data]
        metrics=torch.empty((10,n,3),dtype=torch.float64,device=self.device)
        bad=torch.full((width,),-1,dtype=torch.int32,device=self.device)
        torch.cuda.synchronize()
        uploaded=perf_counter()
        status=self.run(torch.cuda.current_stream().cuda_stream,width,threads,n,
                        *[x.data_ptr() for x in (*gpu,metrics,bad)])
        if status:
            raise RuntimeError(('launch error',status))
        torch.cuda.synchronize()
        kernel=perf_counter()
        failed=bad.cpu().numpy()
        if np.any(failed!=-1):
            raise ArithmeticError(('world and substep',np.where(failed!=-1),failed))
        s=gpu[4].cpu().numpy();m=metrics.cpu().numpy()
        if not np.array_equal(gpu[0].cpu().numpy(),data[0]) or not np.array_equal(gpu[1].cpu().numpy(),offsets):
            raise ArithmeticError('Parameter or ragged offset mutation')
        out=[(s[a:b],m[:,a:b]) for a,b in zip(offsets[:-1],offsets[1:])]
        assert sum(len(x) for x,y in out)==n
        end=perf_counter()
        return out,np.array([assembled-t0,uploaded-assembled,kernel-uploaded,end-kernel,end-t0])


def check(row,pair,baseline,truth):
    state,metric=pair
    f=grf(row,metric)
    actual=grf(row,baseline[1])
    errors=dict(state=np.max(abs(state-baseline[0])),
       force_N=np.max(abs(f-actual)),residual_MPa=metric[:,:,1].max(),principal_strain=metric[:,:,2].max())
    mask=metric[:,:,0]>0
    if not (all(v<=LIMITS[k] for k,v in errors.items()) and np.array_equal(mask,baseline[1][:,:,0]>0)):
        raise ArithmeticError(('material hard gate',row['name'],row['history'],row['tick'],errors))
    if truth:
        errors.update(archive_F_N=float(np.max(abs(f-row['stored_F']))),
                      archive_state=float(np.max(abs(state-row['stored_state']))))
        if not (np.array_equal(mask[-1],row['stored_loaded']) and errors['archive_F_N']<=LIMITS['force_N']
                and errors['archive_state']<=LIMITS['state']):
            raise ArithmeticError(('archive mismatch',row['name'],row['tick'],errors))
    return dict(nodes_in=len(state),nodes_out=len(state),n_active=int(mask.sum()),
          free_recovery_nodes=int((np.linalg.norm(row['state'][:,2:4],axis=1)>0).sum()),
          peak_plane_depth_m=float(np.max(-.05*row['normal'][mask],initial=0.)),
          force_impulse_xyz_Ns=(f.sum(axis=(0,1))*DT).tolist(),
          interface_work_on_foot_J=float(np.sum(f*row['vel'])*DT),
          abs_delta_impulse_xyz_Ns=np.abs((f-actual).sum(axis=(0,1))*DT).tolist(),
          abs_delta_interface_work_J=abs(float(np.sum((f-actual)*row['vel'])*DT)),
          overflow=0,first_error=None,**errors)


def main(jobs,dest):
    tic=perf_counter()
    rows=list(specimens(jobs))
    assert len(rows)==64
    prepare=perf_counter()-tic
    gpu=GPU()
    before=perf_counter()
    gpu(rows[:1])
    cold=perf_counter()-before
    results=[];per=[];isolated={};rng=np.random.default_rng(630511)
    primary=[cpu(p) for p in rows]
    for i,r in enumerate(rows):
        check(r,primary[i],primary[i],True)
    for width in (1,2,8,16,32,64):
        for pattern in ('natural','permuted','adjacent_reset'):
            sequence=np.arange(64) if pattern=='natural' else rng.permutation(64)
            cpu_time=[];gpu_time=[];info=[];exact=0;resets=0
            for j in range(0,64,width):
                ids=sequence[j:j+width]
                flags=[pattern=='adjacent_reset' and bool((j+k)%2) for k in range(width)]
                batch=[dict(rows[i],state=np.zeros_like(rows[i]['state'])) if reset else rows[i]
                       for i,reset in zip(ids,flags,strict=True)]
                resets+=sum(flags)
                for kind in (('gpu','cpu') if (j//width)%2 else ('cpu','gpu')):
                    if kind=='cpu':
                        start=perf_counter()
                        expected=[cpu(x) for x in batch]
                        cpu_time.append(perf_counter()-start)
                    else:
                        observed,elapsed=gpu(batch)
                        gpu_time.append(elapsed)
                for i,reset,row,exp,obs in zip(ids,flags,batch,expected,observed,strict=True):
                    item=check(row,obs,exp,not reset)
                    info.append(item)
                    if reset:
                        continue
                    if i not in isolated:
                        isolated[i]=obs
                        per.append(dict(job=row['name'],history=row['history'],shift_ms=row['shift_ms'],
                            tick=row['tick'],source_sha256=row['source_sha256'],material_sha256=row['material_sha256'],
                            new_cells=row['new_cells'],**item))
                    else:
                        if not all(np.array_equal(a,b) for a,b in zip(obs,isolated[i])):
                            raise ArithmeticError(('neighbor changed world',width,pattern,int(i)))
                        exact+=1
            gpu_time=np.stack(gpu_time)
            result=dict(width=width,order=pattern,reset_packets=resets,
               unchanged_world_comparisons=exact,CPU=stats(cpu_time),GPU=stats(gpu_time[:,-1]),
               cpu_over_gpu=sum(cpu_time)/gpu_time[:,-1].sum(),
               packet_equivalents_per_s=64/gpu_time[:,-1].sum(),physical_time_equivalent_s_per_s=.128/gpu_time[:,-1].sum(),
               phases_s=dict(zip(('packing','upload_allocate_sync','kernel_sync','readback_and_parameter_check','whole'),
                                 gpu_time.sum(0))),max_abs={k:max(obs[k] for obs in info) for k in LIMITS},
               peak_nodes=max(x['nodes_in'] for x in info),sum_column_substeps=sum(x['nodes_in'] for x in info)*10,
               peak_abs_impulse_error_Ns=np.max([x['abs_delta_impulse_xyz_Ns'] for x in info],axis=0).tolist(),
               peak_abs_interface_work_error_J=max(x['abs_delta_interface_work_J'] for x in info),
               over_2ms_batches=int((gpu_time[:,-1]>.002).sum()))
            results.append(result)
            print(width,pattern,result['cpu_over_gpu'],result['max_abs'],flush=True)
    report=dict(schema='w63-tm02-observed-fp64-v2',weights='Original W63 material parameters without adaptation.',
        population='8 rv3 development parents x loaded/fresh quick x 4 snapshots (-20, 0, 20, 100ms relative to first 500Hz tick at/after RR hit). 10 measured 0.2ms boundaries per packet. No new robot or candidate rollout.',
        validation='Every physical world checked against stored state, recorded force and CPU ReferenceColumns. Adjacent virgin resets deliberately differ from archive and use a matched CPU calculation. All outputs compared before accepting.',
        timing='Material Newton packets only, including host packing and device readback. Geometry extraction and force reduction excluded from both timing paths. Width-64 timing is one call per order; no tail inference from a single call.',
        limits=LIMITS,script_sha256=sha(Path(__file__)),kernel_sha256=sha(Path(__file__).with_suffix('.cu')),
        cpu_reference_sha256=sha(Path('src/tm02/s1_material.py')),device=torch.cuda.get_device_name(),
        sources_and_geometry_io_s=prepare,cold_one_packet_s=cold,peak_cuda_allocated_B=torch.cuda.max_memory_allocated(),
        scenarios=results,per_packet=per,wall_s=perf_counter()-tic,measured_GPU_packets=1152,
        additional_cold_GPU_packets=1,measured_CPU_packets=1152,additional_CPU_archive_checks=64,
        new_robot_steps=0,planner_rollouts=0,training_updates=0,matched_E30=False)
    dest.write_text(json.dumps(report,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
