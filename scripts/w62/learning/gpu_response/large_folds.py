"""Use real GPU memory for additional distinct fit examples at the earned matched reference nodes."""
from datetime import datetime
import fcntl
import gc
import math
import time

import numpy as np
import torch

from w62.learning.gpu_response.data import load_set,fold_data
from w62.learning.gpu_response.kernel import Models,tensor,state_kernel,action_kernel
from w62.learning.gpu_response.optimize import evaluate
from w62.learning.gpu_response.paths import ROOT,STORE,DEST,LEDGER,read,write,digest
from w62.learning.gpu_response.score import ordinary,counterfactuals

GIB=2**30
CONF=ROOT/'experiments/terrain_memory/w62/learning/dedicated-large-folds.json'
CFG=read(CONF)


class SerialKernels(Models):
    def __init__(self,fold):
        self.device='cuda';self.x=tensor(fold['X'],'cuda');self.a=tensor(fold['A'],'cuda');self.mode=tensor(fold['M'],'cuda')
        y=tensor(fold['Y'],'cuda');n=len(y);alpha=[];residual=[]
        for conditioned in (False,True):
            matrix=torch.empty((n,n),device='cuda',dtype=y.dtype)
            for i in range(0,n,1024):
                s=slice(i,i+1024);band=state_kernel(self.x[s],self.x)
                if conditioned:band.mul_(action_kernel(self.a[s],self.mode[s],self.a,self.mode))
                matrix[s]=band
            matrix.diagonal().add_(.1)
            chol,info=torch.linalg.cholesky_ex(matrix)
            if int(info.item())!=0:raise ValueError('Registered ridge matrix failed Cholesky')
            weights=torch.cholesky_solve(y,chol);residual.append(float((matrix@weights-y).norm()/y.norm()))
            alpha.append(weights);del matrix,chol;torch.cuda.empty_cache()
        self.alpha=torch.stack(alpha);self.rows=n;self.relative_residual=residual


def run_stage(label):
    stage=STORE/'stages'/label
    scored=DEST/'stages'/label/'measured-outcome.json'
    answers=DEST/'large-support'/label
    terminal=LEDGER/'training-lifecycle.json'
    if not scored.is_file():
        if terminal.is_file():
            from w62.learning.gpu_response.study import caps
            required=int(label.rsplit('-',1)[1])//256
            if any(n<required for n in caps().values()):
                for seed in CFG['held_learning_seeds']:
                    write(answers/(str(seed)+'.json'),dict(status='blocked_missing_registered_training_node',node=label,seed=seed))
                return True
        return False
    required=int(label.rsplit('-',1)[1])//256
    if any(n<required for n in read(stage/'dataset.json')['caps'].values()):
        for seed in CFG['held_learning_seeds']:
            write(answers/(str(seed)+'.json'),dict(status='blocked_missing_registered_training_node',node=label,seed=seed))
        return True
    data,anchors,indices=load_set(read(stage/'dataset.json')['caps'])
    for seed in CFG['held_learning_seeds']:
        out=answers/(str(seed)+'.json')
        if out.exists():continue
        original=read(stage/f'gpu-{seed}'/'scores.json')
        n=original['fold']['unique_real_fit_inputs_before_cap']
        if n<=CFG['reference_rows']:
            write(out,dict(status='all_distinct_fit_rows_already_used',observed=n));continue
        free,total=torch.cuda.mem_get_info()
        room=min(CFG['maximum_device_GiB']*GIB,free-CFG['free_after_budget_GiB']*GIB)
        # One Gram, one factor, room for the cuSOLVER workspace, row tiles and the 120 RHS.
        cap=int(math.sqrt(max(0,room-4*GIB)/12))
        allocation=STORE/'large-support'/label/str(seed)/'allocation.json'
        if allocation.is_file():
            observed=read(allocation)
            # A denser exact factor needs quadratically more memory. Retain the
            # measured failing size and use a smaller matrix under the same room.
            if room<=observed['room_B']*1.1:
                cap=min(cap,int(.87*observed['attempted_rows']))
        if cap<=CFG['reference_rows'] and allocation.is_file():
            write(out,dict(status='no_extra_distinct_rows_fit_this_device_window',seed=seed,prior_allocation=read(allocation)))
            continue
        if cap<=CFG['reference_rows']:
            write(STORE/'large-support-room.json',dict(free_B=free,needed_more_real_rows_than=CFG['reference_rows'],at=datetime.now().astimezone().isoformat()))
            return False
        fold=fold_data(data,anchors,seed,unique_fit_cap=min(n,cap))
        if list(fold['test'])!=list(np.flatnonzero(data['seed']==seed)):raise ValueError('Changed held-out population')
        torch.cuda.set_per_process_memory_fraction(room/total)
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        try:model=SerialKernels(fold)
        except torch.cuda.OutOfMemoryError as err:
            write(allocation,dict(label=label,held_seed=seed,attempted_rows=len(fold['X']),room_B=room,
                  peak_B=torch.cuda.max_memory_allocated(),reason=str(err),at=datetime.now().astimezone().isoformat()))
            raise
        scores,_=ordinary(data,fold,model)
        paired,operators=counterfactuals(data,fold,model)
        for k,bank in operators.items():
            center=np.mean([s['response_midpoint'] for s in bank['state']],axis=0)
            for s in bank['state']:s.update(response_midpoint=center.tolist(),response_slope=[0.]*len(center))
            paired[k]['geometry_ranking']['state']=paired[k]['geometry_ranking']['held']
        wall=time.perf_counter()-start;raw=STORE/'large-support'/label/str(seed);raw.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(raw/'weights.npz',**model.save_arrays(fold))
        write(raw/'signed-operators.json',operators)
        steps=evaluate(data,indices,fold['anchors'],operators)
        write(raw/'optimizer.json',steps)
        write(out,dict(status='measured',label=label,seed=seed,config_sha256=digest(CONF),matched_reference_sha256=digest(scored),
            available_distinct_fit_rows=n,registered_reference_rows=original['fold']['actual_fit_inputs'],achieved_fit_rows=len(fold['X']),
            matched_heldout_events=len(fold['test']),physical_anchors=len(steps),training_key_sha256=fold['info']['training_key_sha256'],
            actual_GPU_budget_B=room,peak_GPU_allocated_B=torch.cuda.max_memory_allocated(),peak_GPU_reserved_B=torch.cuda.max_memory_reserved(),
            fit_and_heldout_score_wall_s=wall,relative_solve_residual=model.relative_residual,
            actual_optimizer_action_steps_within_measured_budget=sum(r['updates']['action']['within_original_response_budget'] for r in steps.values()),
            ordinary_errors=scores,paired_action_ranking={k:v['geometry_ranking']['action'] for k,v in paired.items()},original_branch_scope='matching 256-event optimizer replays; native training weights untouched',
            new_physical_steps=0,formal_updates=0))
        del model,fold;gc.collect();torch.cuda.empty_cache()
    return True


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with (STORE/'large-support.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        waiting={f'matched-{n:05d}' for n in CFG['nodes']}
        while waiting:
            for label in sorted(waiting.copy()):
                try:done=run_stage(label)
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache();write(STORE/'large-support-allocation.json',dict(label=label,reason=str(e)));done=False
                if done:waiting.remove(label)
            if waiting:time.sleep(35)


if __name__=='__main__':main()
