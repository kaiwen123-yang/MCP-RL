"""Apply the exact action-independent secant to saved state-only forecasts and re-evaluate their optimizer steps."""
import copy
import fcntl
import time

import numpy as np
import torch

from w62.learning.gpu_response.data import load_set,fold_data
from w62.learning.gpu_response.optimize import evaluate
from w62.learning.gpu_response.paths import DEST,STORE,LEDGER,digest,read,write
from w62.learning.gpu_response.score import rank


def correct(folder):
    dst=DEST/'stages'/folder.name/'canonical-state-control.json'
    if dst.is_file():return
    base=DEST/'stages'/folder.name/'measured-outcome.json'
    if not base.is_file():return
    caps=read(folder/'dataset.json')['caps']
    data,anchors,indices=load_set(caps)
    checks={};changed=0
    for seed in (6201,6202,6203):
        sub=folder/f'gpu-{seed}';saved=read(sub/'predicted-operators.json');scores=read(sub/'scores.json')['paired']
        model=copy.deepcopy(saved);row={}
        for label,bank in model.items():
            states=bank['state'];center=np.mean([s['response_midpoint'] for s in states],axis=0).tolist()
            previous=max(np.linalg.norm(x['response_slope']) for x in states)
            for s in states:
                s.update(response_midpoint=center,response_slope=[0.]*len(center))
            truth={int(k):v for k,v in scores[label]['geometry_ranking']['state']['measured_mode_curvatures'].items()}
            fixed=rank({k:0. for k in truth},truth)
            changed+=scores[label]['geometry_ranking']['state']['least_sensitive_candidates']!=fixed['least_sensitive_candidates']
            row[label]=dict(roundoff_slope_norm_before=float(previous),canonical_ranking=fixed)
        fold=fold_data(data,anchors,seed)
        consumer=evaluate(data,indices,fold['anchors'],model)
        checks[str(seed)]=dict(anchors=row,state_only_optimizer={k:r['updates'].get('state',r['updates'].get('State')) for k,r in consumer.items()})
    write(dst,dict(source_sha256=digest(base),method='At one physical state the action-independent kernel has one predicted midpoint for every mode and zero signed action derivative. Ordinary predictions and fitted weights retain their measured values.',
        changed_mode_tie_sets=changed,by_seed=checks,new_physical_steps=0,formal_policy_updates=0))


def main():
    torch.set_num_threads(1)
    with (STORE/'state-control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for folder in sorted((STORE/'stages').glob('*')):
                if folder.is_dir():correct(folder)
            if (LEDGER/'training-lifecycle.json').exists() and (DEST/'stages/matched-08192/canonical-state-control.json').exists():return
            time.sleep(32)


if __name__=='__main__':main()
