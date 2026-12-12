"""Matched k>=65 readouts of frozen analytic, MLP, FT and MF models.
No training, scheduling, physics or replacement of archived scores.
The output root must be dedicated to these new readouts.
"""
from pathlib import Path
import os,sys,argparse
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'force'),str(HERE.parent/'transformers')]
import torch
import force_transformer
import force_model
from force_data import read,require,sha,save
import medium_eval as ev

ROOT=Path('/root/autodl-tmp')
LEGACY=ROOT/'MCP-RL-p04-e6b0bda33554/work/p04'
FT=ROOT/'MCP-RL-p04-a27266098c02/work/p04'
CACHE=LEGACY/'P04-dev-force-prepare/cache'
METHODS=(*ev.common.BASES,*force_model.METHODS,*force_transformer.HISTORY,*ev.METHODS)

def binding(method,seed,device='cpu',legacy=LEGACY,ft=FT,medium=None):
    require(method in METHODS,'unknown method')
    if method in ev.common.BASES:
        require(seed is None,'analytic baselines have no seed')
        return None,{'pd1':1,'pd9':9,'privileged_grf1':1}[method],dict(family='analytic',method=method)
    require(seed in (7651,7652,7653),'unregistered seed')
    tag=f'{method}-{seed}'
    if method in force_model.METHODS:
        root=Path(legacy)/('P04-dev-force-'+tag);dest=root/tag;weights=dest/'weights.pt'
        rec=read(root/'receipt.json');train=read(dest/'complete.json')
        require(rec['id']==root.name and rec['sha256']==sha(dest/'scores.json'),'MLP result lineage')
        require(train['checkpoint']==sha(weights) and train['registered_budget'] and train['steps']==1536,'MLP budget')
        net,w=force_model.load_network(weights,device)
        require(w['method']==method and w['seed']==seed and w['manifest']==ev.PIN and w['history']==9,'MLP cache')
        return net,9,dict(family='MLP',source=root.name,weight_sha=train['checkpoint'],receipt=sha(root/'receipt.json'))
    previous=method in force_transformer.HISTORY
    require(previous or medium is not None,'provide the frozen medium work/p04 directory')
    root=Path(ft if previous else medium)/(('P04-dev-FT-' if previous else 'P04-dev-MF-')+tag)
    r=read(root/'receipt.json');weights=root/'weights.pt'
    require(r['ok'] and r['id']==root.name and r['method']==method and r['seed']==seed,'ticket identity')
    require(r['training_complete'] and r['roundtrip'] and r['evaluation_complete'] and r['manifest']==ev.PIN,'training receipt')
    require(r['checkpoint']==r['files']['weights.pt']==sha(weights) and
            r['scores_sha256']==sha(root/'scores.json'),'weights or original score changed')
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    c=ck['config']
    require(ck['step']==r['optimizer_steps']==(3072 if previous else 4096),'incomplete optimizer budget')
    require(c['method']==method and c['seed']==seed and c['manifest']==ev.PIN,'weights metadata mismatch')
    if previous:
        require(r['source_sha256']['force_transformer.py']==sha(force_transformer.__file__),'FT architecture drift')
        n=force_transformer.ForceTransformer(method);h=force_transformer.HISTORY[method]
    else:
        import medium_model
        require(c['model_sha']==sha(medium_model.__file__) and c['kind']==('teacher' if method=='teacher' else 'student'),'MF architecture drift')
        n=medium_model.MediumForce(c['kind']);h=medium_model.HISTORY
    n.load_state_dict(ck['model'],strict=True)
    return n.to(device).eval(),h,dict(family='FT' if previous else 'MF',source=root.name,
        weight_sha=r['checkpoint'],receipt=sha(root/'receipt.json'),sample_sha=r['sample_sha256'])

def rescore(cache,dest,method,seed=None,device='cpu',*,legacy=LEGACY,ft=FT,medium=None,include_p1=True,p1_only=False):
    """One new readout. The old model uses its native history and fixed weights."""
    if str(device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    net,h,info=binding(method,seed,device,legacy,ft,medium)
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    rec=dict(method=method,seed=seed,history=h,first_tick=ev.FIRST,device=str(device),precision='float32',
        manifest=ev.PIN,inputs=info,driver_sha=sha(__file__),scorer_sha=sha(ev.__file__),updates=0,new_physics=0,closed_loop=False)
    if not p1_only:
        scores,rows=ev.score(cache,net,method,seed,device,h)
        if 'weight_sha' in info:scores['weight_sha']=info['weight_sha']
        ev.write_score(dest,scores,rows)
        rec.update(scores_sha256=sha(dest/'scores.json'),roster_sha256=scores['roster_sha256'])
    if include_p1 or p1_only:
        import medium_p1 as p1
        folder=dest/'p1';folder.mkdir()
        p1.evaluate_p1(folder,net,method,seed,device,h)
        rec.update(p1_sha256=sha(folder/'summary.json'),p1_scorer_sha=sha(p1.__file__))
    save(dest/'readout_receipt.json',rec)
    return rec

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=METHODS);parser.add_argument('--seed',type=int)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda','cuda:0'))
    parser.add_argument('--cache',type=Path,default=CACHE)
    parser.add_argument('--legacy',type=Path,default=LEGACY)
    parser.add_argument('--ft',type=Path,default=FT)
    parser.add_argument('--medium',type=Path)
    scope=parser.add_mutually_exclusive_group()
    scope.add_argument('--p1-only',action='store_true')
    scope.add_argument('--without-p1',action='store_true')
    x=parser.parse_args()
    torch.set_num_threads(1)
    print(rescore(x.cache,x.dest,x.method,x.seed,x.device,legacy=x.legacy,ft=x.ft,medium=x.medium,
            include_p1=not x.without_p1,p1_only=x.p1_only))
