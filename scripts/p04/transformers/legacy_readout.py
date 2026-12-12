"""Read-only bridge to the original force cache and 15 archived references.

Call collect(work) where work is the old frozen work/p04 directory.
In the training tree use 'python -B legacy_readout.py --stream' for a
compressed, stdout-only result. The optional local receiver accepts --ssh-read
and --out and writes only reduced tables on the machine running this script.
No new fold, optimization, or physics is created.
"""
import argparse,base64,collections,csv,hashlib,json,os,subprocess,sys,zlib
from pathlib import Path
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
HERE=Path(__file__).resolve().parent
DEFAULT=Path('/root/autodl-tmp/MCP-RL-p04-e6b0bda33554/work/p04')
PIN='ae165fc6a86974e511efeb4ccba1b3fb49680c718aa713ca00bb9a30e98e403e'

def collect(work):
    work=Path(work)
    sys.path[:0]=[str(HERE),str(work.parents[1]/'scripts/p04/force')]
    import transformer_eval as e
    from force_data import read,sha,require,native
    from force_model import load_network,deterministic
    from go2_force import commands,verify
    cache=work/'P04-dev-force-prepare/cache'
    require(sha(cache/'manifest.json')==PIN,'changed cache')
    deterministic(0,'cpu')
    runs={}
    for method,seed in commands():
        tag=method if seed is None else f'{method}-{seed}'
        root=work/('P04-dev-force-'+tag)
        proof=read(root/'receipt.json');folder=root/tag
        require(sha(folder/'scores.json')==proof['sha256'] and proof['id']==root.name,'legacy receipt mismatch')
        old=verify(cache,folder,method,seed)
        net=None
        if seed is not None:
            net,cfg=load_network(folder/'weights.pt','cpu')
            require(cfg['manifest']==PIN and cfg['seed']==seed and cfg['method']==method and cfg['history']==9,'baseline identity')
        runs[tag]=dict(method=method,seed=seed,net=net,weight_sha=old.get('weight_sha'),score_sha=proof['sha256'],
                       pts=[],events=[])
    require(len(runs)==15,'baseline roster')
    roster=hashlib.sha256();seen=set()
    for m,z in e.cache_rows(cache,set(e.SPLITS)):
        key=(m['split'],m['parent'],m['branch'])
        require(key not in seen,'duplicate branch');seen.add(key)
        roster.update(json.dumps([*key,m['clock'],e.FIRST,m['n']],separators=(',',':')).encode())
        for model in runs.values():
            method=model['method'];seed=model['seed']
            pred=e.ref_prediction(z,method) if model['net'] is None else e.predict(model['net'],z['x'],z['pd'],9,'cpu')
            pred[:e.FIRST]=float('nan')
            pts,events,_=e.per_branch(m,z,pred,method,seed)
            model['pts'].extend(pts);model['events'].extend(events)
    scores=[];parents=[];events=[];groups=[];windows=[];refkeys=None
    for tag,r in runs.items():
        p=r.pop('pts');v=r.pop('events');r.pop('net')
        e.regression_check(p,v,r['method'])
        for split in e.SPLITS:
            s,per=e.split_report(p,v,split)
            w=s['windows']
            for rule,h in s['events'].items():
                scores.append(dict(run=tag,split=split,rule=rule,**r,parents=s['parents'],branches=s['branches'],
                    valid_ticks=s['valid_ticks'],no_post_release_lift=s['no_post_release_lift'],absent_slots=s['absent_event_slots'],
                    all_parent_mae_N=w['all']['parent_mae_N'],transition_parent_mae_N=w['transition']['parent_mae_N'],
                    quiet_parent_mae_N=w['quiet']['parent_mae_N'],hold200_parent_mae_N=w['hold200']['parent_mae_N'],
                    release1_parent_mae_N=w['release1']['parent_mae_N'],hold200_four_fp=w['hold200']['four_fp'],
                    hold200_four_fn=w['hold200']['four_fn'],
                    **{k:x for k,x in h.items() if not isinstance(x,dict)},
                    **{f'{base}_{metric}_{stat}':val for base,d in h['switches'].items() for metric,b in d.items() for stat,val in b.items()}))
            parents.extend(dict(run=tag,**row) for row in per)
        keys=sorted((x['split'],x['parent'],x['branch'],x['ordinal'],x['legs'],x['truth_ms'],x['censor_reason'])
                    for x in v if x['rule']=='median')
        if refkeys is None:refkeys=keys
        require(refkeys==keys,'event population drift')
        for x in v:
            events.append(dict(run=tag,**{k:x[k] for k in (
                'split','parent','branch','ordinal','legs','rule','truth_ms','detected_ms','error_ms','state',
                'sustained_at_detection','physical_event_confirmed','within10_without_sustained',
                'within10_confirmed_and_sustained','censor_reason','detection_tick','start_tick','end_tick_exclusive')}))
        for x in p:
            windows.append(dict(run=tag,**{k:x[k] for k in ('split','parent','branch','window','foot_ticks',
                    'mae_N','p95_N','false_pos','false_neg','four_fp','four_fn','pd1_net','pd9_net')}))
    require(len(scores)==54 and len(seen)==198 and len(refkeys)==329,'expected complete frozen validation + stress')
    result=dict(first_tick=e.FIRST,batch_cap=e.BATCH,manifest=PIN,roster_sha256=roster.hexdigest(),branches=len(seen),
        unique_events=len(refkeys),methods=list(runs),scores=scores,parents=parents,events=events,windows=windows,
        scope='Common k >= 33. Offline evaluation of three analytic and twelve old fixed MLPs. No model selection or updates.')
    return json.loads(json.dumps(result,allow_nan=False,default=native))

def write_tables(d,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    hashes={}
    for key in ('scores','events','parents','windows'):
        rows=d[key];fields=list(dict.fromkeys(k for r in rows for k in r))
        p=out/(key+'.csv')
        with p.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    doc={k:v for k,v in d.items() if k not in ('events','parents','windows')}
    doc['tables']=hashes
    doc['evaluator_sha256']=hashlib.sha256((HERE/'transformer_eval.py').read_bytes()).hexdigest()
    doc['reader_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'summary.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    print(d['roster_sha256'],len(d['scores']),'rows',len(d['events']),'event decisions',len(d['windows']),'windows')

def remote_read():
    # Pipe the two exact sources into a transient interpreter. No remote staging.
    src=(HERE/'transformer_eval.py').read_bytes()
    payload=('import sys,types,base64,os\n'
      'mod=types.ModuleType("transformer_eval")\n'
      'sys.modules[mod.__name__]=mod\n'
      'exec(compile(base64.b64decode('+repr(base64.b64encode(src))+'),"transformer_eval.py","exec"),vars(mod))\n'
      'sys.argv=["legacy_readout.py","--stream"]\n').encode()+Path(__file__).read_bytes()
    cmd='cd '+DEFAULT.parents[1].as_posix()+' && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/scripts/p04/force && nice -n 16 work/envs/d57/bin/python -B -'
    proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',cmd],input=payload,stdout=subprocess.PIPE,check=True)
    return json.loads(zlib.decompress(base64.b64decode(proc.stdout.strip(),validate=True)))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--ssh-read',action='store_true')
    ap.add_argument('--stream',action='store_true')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--work',type=Path,default=DEFAULT)
    args=ap.parse_args()
    if args.stream==bool(args.out):ap.error('choose --stream or --out')
    rec=remote_read() if args.ssh_read else collect(args.work)
    if args.stream:print(base64.b64encode(zlib.compress(json.dumps(rec,separators=(',',':')).encode(),6)).decode('ascii'))
    else:write_tables(rec,args.out)
