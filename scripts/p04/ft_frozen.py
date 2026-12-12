"""Validated final FT weights, one matched four-method seed per CPU-only readout."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import sys
from pathlib import Path
import numpy as np
import torch
from p04.force_timing import devices, verify_job
from p02x.resident import POOL, ROOT, head
from p02x.storage import now
from force_data import require, read, sha, save

TF = Path(__file__).parent/'transformers'
sys.path.insert(0,str(TF))
from force_transformer import ForceTransformer,HISTORY
from transformer_train import PIN,SEEDS,STEPS,BATCH,parameters_hash,name
from transformer_eval import FIRST

SOURCE='a27266098c02c87bdb5a08d02ba3a6516b0a9cb2'
ROSTER='e326a7f449e7391ee09ea4f0bedb4f39f7b18aeec1961e74a6143bc24685c48b'


def model(method,seed):
    tag=name(method,seed)
    ticket=POOL/'jobs'/(tag+'.json')
    lease=read(ticket)
    require(lease['job']==tag and lease['state']=='ended' and lease['exit_code']==0,'open FT ticket '+tag)
    root=Path(lease['runtime'])
    path=root/'work/p04'/tag
    rec=read(path/'receipt.json')
    require(root.name=='MCP-RL-p04-'+SOURCE[:12] and rec['source']==SOURCE and rec['id']==tag and
            rec['ok'] and rec['training_complete'] and rec['evaluation_complete'] and rec['roundtrip'] and
            rec['optimizer_steps']==STEPS==3072 and rec['batch']==BATCH==2048 and rec['windows']==STEPS*BATCH and
            rec['manifest']==PIN and rec['first_tick']==FIRST==33 and rec['history']==HISTORY[method] and
            rec['method']==method and rec['seed']==seed and rec['input_lag_ticks']==1,'FT receipt '+tag)
    for key in ('force_transformer.py','transformer_eval.py','transformer_train.py','force_data.py'):
        local=(TF if key!='force_data.py' else TF.parent/'force')/key
        require(sha(local)==rec['source_sha256'][key],'source drift '+key)
    for file in ('start.json','training.json','weights.pt','scores.json'):
        require(sha(path/file)==rec['files'][file],'artifact drift '+file)
    # The original training invocation evaluated the loaded network directly.
    # Its scores.json has no weight_sha. receipt.json binds both digests.
    scores=read(path/'scores.json')
    require(rec['scores_sha256']==rec['files']['scores.json'] and rec['checkpoint']==rec['files']['weights.pt']
            and scores.get('weight_sha',rec['checkpoint'])==rec['checkpoint'] and scores['manifest']==PIN
            and scores['method']==method and scores['seed']==seed and scores['first_tick']==FIRST
            and scores['history']==HISTORY[method] and scores['roster_sha256']==ROSTER
            and scores['scorer_sha']==rec['source_sha256']['transformer_eval.py']
            and scores['precision']=='float32' and scores['stress']['branches']==88,'score binding '+tag)
    for file,digest in scores['tables'].items():
        require(sha(path/file)==digest==rec['files'][file],'score table drift '+file)
    ckpt=torch.load(path/'weights.pt',map_location='cpu',weights_only=True)
    start=read(path/'start.json')
    train=read(path/'training.json')
    require(ckpt['config']==start and ckpt['step']==STEPS and start['training_only'] and not rec['training_only']
            and all(rec[k]==v for k,v in start.items() if k!='training_only')
            and train['checkpoint']==rec['checkpoint'] and train['final_parameters']==rec['final_parameters'],
            'wrong final checkpoint')
    net=ForceTransformer(method).eval()
    net.load_state_dict(ckpt['model'],strict=True)
    require(parameters_hash(net)==rec['final_parameters']!=rec['initial_sha256'],'parameter identity')
    return net,dict(id=tag,weight_sha=rec['checkpoint'],score_sha=rec['scores_sha256'],
                    receipt_sha=sha(path/'receipt.json'),ticket_sha=sha(ticket),history=net.history,
                    parameters=rec['parameters'],sampling=rec['sample_sha256'],source=SOURCE)


def setup(kind,seed,driver):
    require(kind in ('timing','p1') and seed in SEEDS and os.getenv('W61_SLOTS')
            and os.getenv('CODEX_HOOK')=='0','W61 FT readout')
    machine=devices()
    out=ROOT/'work/p04'/f'P04-dev-FT{kind}-{seed}'
    source=head()
    require(ROOT.name=='MCP-RL-p04-'+source[:12] and out.with_suffix('.issued').read_text().strip()==source,
            'frozen readout ticket')
    cache=verify_job('prepare','cache/manifest.json')/'cache'
    require(sha(cache/'manifest.json')==PIN,'force data identity')
    nets,bindings={},{}
    for method in HISTORY:
        nets[method],bindings[method]=model(method,seed)
    require(len(nets)==4 and len({r['sampling'] for r in bindings.values()})==1,'matched training batches')
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(id=out.name,seed=seed,source=source,started=now(),first_tick=FIRST,manifest=PIN,
              model_source=SOURCE,models=bindings,driver_sha=sha(driver),loader_sha=sha(__file__),
              machine=machine,device='cpu',precision='float32',offline=True,closed_loop=False,
              new_physics=0,updates=0,wall_deadline=None)
    return out,cache,nets,meta


def finish(out,meta,**result):
    files={p.name:sha(p) for p in out.iterdir() if p.is_file()}
    save(out/'summary.json',dict(meta,ok=True,finished=now(),load_end=os.getloadavg(),artifacts=files,**result))
    save(out/'receipt.json',dict(id=out.name,source=meta['source'],seed=meta['seed'],ok=True,
         proof=str(out/'summary.json'),sha256=sha(out/'summary.json'),files=files,offline=True,
         closed_loop=False,models=meta['models'],new_physics=0,updates=0))
