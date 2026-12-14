"""Out-of-process scoring of all final actors with the locked P04 baseline panels and full first failures."""
from p06.common import *
from p06 import train
from p04 import e12_eval as ref,e12_score as scorer
from p03.cmd_common import provenance
import torch,time

def driver(seed):
    data=(HERE/'train.py').read_bytes()
    if seed<=7813:
        # The only change between the first and extended cohorts was the seed allowlist.
        data=data.replace(b'SEEDS=(7811,7812,7813,7814,7815,7816,7817,7818,7819)',b'SEEDS=(7811,7812,7813)')
    return hashlib.sha256(data).hexdigest()

def locked_score(src,out):
    check(src.resolve()!=out.resolve() and src.resolve() not in out.resolve().parents,'separate score tree')
    out.mkdir(exist_ok=False)
    final=scorer.outcome(src,out)
    check(final['stops']['n']==320 and final['all384']['n']==384,'retained denominator')
    return final

def evaluate(path,rev,arm,seed,panel):
    t0=time.perf_counter()
    check(panel in ref.PANELS and seed in train.SEEDS and arm in train.ARMS,'panel')
    task=PREFIX+f'gait-{arm}-{seed}'
    src,rec=complete(task);start=read(src/'start.json')
    file=src/'update-000512.pt'
    check(rec['arm']==arm and rec['training_complete']and rec['update']==512 and rec['optimizer_steps']==16384 and
          rec['seed']==seed and rec['checkpoint']['sha256']==sha(file) and rec['physics_steps']==838860800,'budget')
    check(start['driver']==driver(seed) and start['support_source']==sha(HERE/'support.py'),'training code')
    state=torch.load(file,weights_only=True,map_location='cpu')
    check(state['treatment']==arm and state['arm']=='keep_avg','actor identity')
    check(all(v==start['source_files'][k]for k,v in provenance().items() if k!='source'),'physics drift')
    meta=dict(checkpoint_arm='keep_avg',seed=seed,checkpoint=sha(file),initial_sha256=rec['initial_sha256'],
              schedule_sha256=rec['schedule_sha256'],arm=arm,training=task,train_source=start['source_files'],
              panel=panel,updates=0,at=now(),source=rev,training_record=sha(src/'receipt.json'),deadline=None)
    put(path/'start.json',meta)
    put(path/'live.json',dict(phase='simulation',at=now()))
    original=PREFIX+f'panel-{arm}-{seed}-{panel}'
    check(not (POOL/(original+'.json')).exists() and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+original+'.issued')),'already issued')
    source=path/'recordings'
    source.mkdir()
    result=ref.simulate('keep_avg',panel,train.config(arm,seed),file,source,meta)
    check(result['ok'] and result['new_native_steps']==23040000 and result['requested']==384,'panel identity')
    put(path/'raw.json',result)
    put(path/'live.json',dict(phase='score',at=now()))
    final=locked_score(source,path/'score')
    put(path/'summary.json',final)
    return dict(ok=True,original=original,arm=arm,seed=seed,panel=panel,task=task,checkpoint=meta['checkpoint'],
                matrix=result['metrics']['matrix_sha256'],training_source=rec['source'],decisions=600*384,
                physics_steps=result['new_native_steps'],stops=final['stops'],rule=scorer.RULE,
                primary='exchange_joint',elapsed_s=time.perf_counter()-t0)
def rescore(path,rev,arm,seed,panel):
    t0=time.perf_counter()
    check(panel in ref.PANELS and seed in train.SEEDS and arm in train.ARMS,'panel')
    name=PREFIX+f'panel-{arm}-{seed}-{panel}'
    old=POOL/(name+'.json')
    lease=read(old)
    check(lease['job']==name and lease['state']=='ended' and lease['exit_code']==1 and
          lease['command'][1:]==['-B','-u','-m','p06.panel',arm,str(seed),panel],'prior identity')
    root=Path(lease['runtime'])
    src=root/'work/p04'/name
    error=read(src/'error.json')
    r=read(src/'raw.json')
    meta=read(src/'start.json')
    check(root.parent==BASE and root.name=='MCP-RL-p04-'+r['source'][:12] and
          (src.parent/(name+'.issued')).read_text().strip()==r['source']==error['source'] and
          error['message']=='write outside source tree' and 'scorer.outcome(path,path)' in error['traceback']
          and read(src/'live.json')['phase']=='score','only recover the known scoring exception')
    task=PREFIX+f'gait-{arm}-{seed}'
    model,rec=complete(task)
    check(r['ok'] and (r['arm'],r['seed'],r['panel'])==(arm,seed,panel) and
          r['requested']==384 and r['new_native_steps']==23040000 and Path(r['recordings'])==src and
          r['training']==task and r['training_record']==sha(model/'receipt.json') and
          r['checkpoint']==rec['checkpoint']['sha256'] and rec['update']==512 and
          all(r[k]==v for k,v in meta.items()),'upstream provenance')
    for rel in ('p04/e12_score.py','p03/e11_work.py','p03/e11_signal.py','p04/e12_eval.py'):
        check(sha(root/'scripts'/rel)==sha(HERE.parent/rel),'changed scoring or simulation code')
    put(path/'live.json',dict(phase='offline_score',at=now()))
    original={v.name:sha(v) for v in sorted(src.iterdir()) if v.is_file() and not v.is_symlink()}
    check(original['commands.npz']==r['metrics']['artifact_sha256'] and
          original['native500.npz']==r['native_sha'],'recording hash mismatch')
    final=locked_score(src,path/'score')
    check(final['all384']==read(src/'signal.json')['performance']['all'],'original outcome mismatch')
    put(path/'summary.json',final)
    # The first ticket failed and is ineligible for the uploader. Include it once, without duplicating raw bytes.
    evidence=path/'original'
    evidence.mkdir()
    for v in original:
        os.link(src/v,evidence/v)
    put(path/'recovery.json',dict(original=lease,original_sha=sha(old),issued=r['source'],files=original,
        original_physics_steps=r['new_native_steps'],new_physics_steps=0,training_updates=0))
    return dict(ok=True,arm=arm,seed=seed,panel=panel,task=task,original=name,checkpoint=r['checkpoint'],
                matrix=r['metrics']['matrix_sha256'],training_source=rec['source'],decisions=0,
                physics_steps=0,stops=final['stops'],rule=scorer.RULE,
                primary='exchange_joint',elapsed_s=time.perf_counter()-t0)

if __name__=='__main__':
    kind,a,n,p=sys.argv[1:]
    worker={'rescore':rescore,'finish':evaluate}[kind]
    run(f'{kind}-{a}-{n}-{p}',worker,a,int(n),p)
