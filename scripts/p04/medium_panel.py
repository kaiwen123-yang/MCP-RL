"""Four independent E65 offline panels. No training, physics or automatic dispatch."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import traceback

import numpy as np
from p02x.resident import ROOT, POOL, head, FLAGS
from p02x.storage import now
from p04.medium import medium_reference as ref
import medium_p1 as challenge
from force_data import sha, read, save, require, table

ev = ref.ev
torch = ref.torch
REV = '76a3a91cf84f192496ba97658a2ada9048a7a57f'
MEDIUM = ROOT.parent/('MCP-RL-p04-'+REV[:12])/'work/p04'
SEEDS = (7651,7652,7653)
GROUPS = ('reference','student','teacher','distill')
ANALYTIC = ('pd1','pd9','privileged_grf1')
MLP = ('history','residual')
FT = ('temporal9','temporal33','leg33','leg33res')
RULE = dict(
    first=65,precision='float32',batch_limit=512,seed_order=SEEDS,
    sample='Native model history retained. Shared evaluation decision k>=65. '
           'Sensor rows k-H through k-1, last issued target through k-2. No recurrent state across branches.',
    controls='Three unseeded analytic references. privileged_grf1 uses delayed true force. '
             'MLP history and residual only, and four transformer methods, three seeds each.',
    MF='Read training-time final scores and all four source tables with hash verification. '
       'No repeat of MF validation or stress scoring. New P1 inference uses those same final weights.',
    P1='64 fixed closed branches. Predicted pass needs both feet continuously above the existing '
       'threshold at 21 consecutive estimates. Truth spans 201 physical samples. '
       '96 selected difficult negatives, 106 difficult positives. Not a population error rate.',
    gate='549 previously eligible native pair-sum opportunities, zero negative opportunities. '
         'Reported vetoes are fixed-trace disagreements, not closed-loop outcomes.',
    aggregation='Each learned method has exactly three training seeds. Equally weighted mean, min, '
                'max and ordered per-seed values. No extra independent branches from repeated seeds.',
    scope='Offline frozen-model evaluation only. No model selection, real sensor calibration or control authority.')


def roster(group):
    require(group in GROUPS,'unregistered panel')
    if group=='reference':
        return [(k,None) for k in ANALYTIC]+[(k,s) for k in (*MLP,*FT) for s in SEEDS]
    return [(group,s) for s in SEEDS]


def tag(method,seed):
    return method if seed is None else f'{method}-{seed}'


def directory(method,seed):
    label = tag(method,seed)
    if method in ANALYTIC+MLP:
        return ref.LEGACY/('P04-dev-force-'+label)
    if method in FT:
        return ref.FT/('P04-dev-FT-'+label)
    return MEDIUM/('P04-dev-MF-'+label)


def lease(folder):
    ticket = POOL/'jobs'/(folder.name+'.json')
    t = read(ticket)
    require(t['job']==folder.name and t['state']=='ended' and t['exit_code']==0
            and Path(t['runtime'])==folder.parents[2],'unclosed or mismatched '+folder.name)
    return sha(ticket)


def verified_scores(path,method,seed,history,weight):
    data = read(path/'scores.json')
    require(data['method']==method and data['seed']==seed and data['history']==history
            and data['manifest']==ev.PIN and data['first_tick']==ev.FIRST==65
            and data['batch_limit']==ev.BATCH==512 and data['precision']=='float32'
            and data['scorer_sha']==sha(ev.__file__) and data['inherited_scorer_sha']==ev.SCORER
            and data['roster_sha256']==ev.ROSTER and data['updates']==data['new_physics']==0
            and not data['closed_loop'] and data.get('weight_sha')==weight,'score identity '+path.name)
    require(set(data['tables'])=={'branches.csv','events.csv','parents.csv','windows.csv'}
            and all(sha(path/k)==v for k,v in data['tables'].items()),'score table hash '+path.name)
    for split in ev.SPLITS:
        ev.validate_split(data[split],split)
        rules = {'median'} if method in ANALYTIC else set(ev.RULES)
        require(set(data[split]['events'])==rules,'report rule drift '+path.name)
    return data


def provenance(method,seed):
    path = directory(method,seed)
    ticket = lease(path)
    r = read(path/'receipt.json')
    require(r['id']==path.name,'training receipt name')
    result = dict(id=path.name,method=method,seed=seed,ticket_sha= ticket,folder=str(path),
                  receipt_sha=sha(path/'receipt.json'))
    if method in ANALYTIC:
        return result
    if method in MLP:
        p = path/tag(method,seed)
        t = read(p/'complete.json')
        require(t['method']==method and t['seed']==seed and t['steps']==1536 and t['registered_budget']
                and t['history']==9 and t['manifest']==ev.PIN and t['model_sha']==sha(ref.force_model.__file__)
                and t['roundtrip'] and t['checkpoint']==sha(p/'weights.pt')
                and r['sha256']==sha(p/'scores.json'),'MLP proof')
        result.update(weight_sha=t['checkpoint'],sample_sha=t['batch_sha256'],budget=1536)
        return result
    budget = 3072 if method in FT else 4096
    require(r['ok'] and r['training_complete'] and r['roundtrip'] and r['evaluation_complete']
            and r['method']==method and r['seed']==seed and r['manifest']==ev.PIN
            and r['optimizer_steps']==r['steps']==budget and r['windows']==budget*r['batch']
            and r['checkpoint']==r['files']['weights.pt']==sha(path/'weights.pt')
            and r['scores_sha256']==r['files']['scores.json']==sha(path/'scores.json'),
            'training identity '+path.name)
    if method in FT:
        require(r['source'][:12]=='a27266098c02' and r['history']==ref.force_transformer.HISTORY[method]
                and r['source_sha256']['force_transformer.py']==sha(ref.force_transformer.__file__),
                'FT architecture drift')
    else:
        mp = Path(ev.__file__).parent
        require(r['source']==REV and r['model_sha']==sha(mp/'medium_model.py')
                and r['train_sha']==sha(mp/'medium_train.py') and r['eval_sha']==sha(ev.__file__)
                and r['first_tick']==r['history']==65 and r['latest_observation_lag']==1
                and r['batch']==2048 and r['initial_sha256']!=r['final_parameters'],'MF receipt drift')
        verified_scores(path,method,seed,65,r['checkpoint'])
        result.update(initial_sha=r['initial_sha256'],final_sha=r['final_parameters'],
                      original_scores_sha=r['scores_sha256'])
        if method=='distill':
            for k in ('student','teacher'):
                sibling = directory(k,seed)
                lease(sibling)
                original = read(sibling/'receipt.json')
                require(original['ok'] and original['sample_sha256']==r['sample_sha256']
                        and original['seed']==seed and original['source']==REV,'distillation pairing')
                if k=='student':
                    require(original['initial_sha256']==r['initial_sha256'],'student initialization')
                else:
                    require(r['teacher']['teacher']==sibling.name and
                            r['teacher']['sha256']==original['checkpoint']==sha(sibling/'weights.pt'),
                            'teacher pairing')
            result['teacher'] = r['teacher']
    result.update(weight_sha=r['checkpoint'],sample_sha=r['sample_sha256'],budget=budget)
    return result


def preflight(group):
    require(sha(ref.CACHE/'manifest.json')==ev.PIN and challenge.FIRST==ev.FIRST and
            challenge.RULES==ev.RULES and tuple(ref.force_model.METHODS)==('now','history','residual','residual_now')
            and set(ref.force_transformer.HISTORY)==set(FT) and tuple(ev.common.BASES)==ANALYTIC,
            'method or cache drift')
    challenge.roster(challenge.FROZEN)
    items = roster(group)
    records = {tag(m,s):provenance(m,s) for m,s in items}
    for family in ((MLP,FT) if group=='reference' else ((group,),)):
        samples = []
        for s in SEEDS:
            fingerprints = {records[tag(m,s)]['sample_sha'] for m in family}
            require(len(fingerprints)==1,'unmatched training windows within family')
            samples.extend(fingerprints)
        require(len(set(samples))==3,'training stream reuse')
    return records


def load(group,records,device):
    nets = {}
    for m,s in roster(group):
        label = tag(m,s)
        net,h,meta = ref.binding(m,s,device,medium=MEDIUM)
        record = records[label]
        require(meta.get('weight_sha')==record.get('weight_sha') and
                (net is None or (not net.training and meta['receipt']==record['receipt_sha'])),
                'binding drift '+label)
        record.update(history=h,family=meta['family'])
        nets[label] = net,m,s,h
    return nets


def p1_report(out,nets,device):
    result,tables = challenge.score_p1(nets,device)
    expected = {label+'/'+rule for label,(_,m,_,_) in nets.items()
                for rule in (('median',) if m in ANALYTIC else ev.RULES)}
    require(set(result['results'])==expected and result['first_tick']==65
            and result['branches']==64 and result['native_gate_candidates']==549
            and result['negative_pair_sum_opportunities']==0 and result['negative_source']==challenge.PIN,
            'P1 coverage')
    for key,stat in result['results'].items():
        a,b = (stat['probes'][k] for k in ('hard_negative','hard_positive'))
        require(a['fp']+a['tn']==a['n']==96 and b['fn']+b['tp']==b['n']==106 and
                stat['gate']['candidates']==stat['gate']['recorded']==549,'P1 labels '+key)
    folder = out/'p1'
    folder.mkdir()
    result.update(scorer_sha=sha(challenge.__file__),artifacts={})
    for name,rows in tables.items():
        f = folder/(name+'.csv')
        table(f,rows)
        result['artifacts'][f.name] = sha(f)
    save(folder/'summary.json',result)
    return result


def metrics(nets,scores,p1):
    rows = []
    for label,(_,method,seed,h) in nets.items():
        x = scores[label]
        for rule in (('median',) if method in ANALYTIC else ev.RULES):
            entry = p1['results'][label+'/'+rule]
            a,b = (entry['probes'][k] for k in ('hard_negative','hard_positive'))
            row = dict(method=method,seed=seed,history=h,rule=rule,
                       p1_fp_of96=a['fp'],p1_fn_of106=b['fn'],
                       p1_parent_fpr=a['fpr']['mean'],p1_parent_fnr=b['fnr']['mean'],
                       p1_veto_of549=entry['gate']['would_veto'],
                       p1_veto_unbound=entry['gate']['veto_unbound'])
            for split,short in [('validation','r1'),('stress','r2')]:
                event = x[split]['events'][rule]
                windows = x[split]['windows']
                for k in ('positive','censored','early','late','miss','within10',
                          'within10_confirmed_and_sustained','within10_before_truth',
                          'within10_lost_after_truth','detected_without_sustained'):
                    row[short+'_'+k] = event[k]
                for k in ('pd1','pd9'):
                    row[short+'_physical_net_vs_'+k] = event['switches'][k]['physical']['net']
                # Point errors are always for P50, irrespective of the event decision rule.
                row[short+'_median_mae_N'] = windows['all']['mae_N']
                row[short+'_parent_median_mae_N'] = windows['all']['parent_mae_N']
                row[short+'_transition_median_mae_N'] = windows['transition']['mae_N']
                row[short+'_release1_median_mae_N'] = windows['release1']['mae_N']
            rows.append(row)
    return rows


def aggregate(rows):
    result = {}
    for m,rule in sorted({(row['method'],row['rule']) for row in rows}):
        subset = [r for r in rows if (r['method'],r['rule'])==(m,rule)]
        seeds = [r['seed'] for r in subset]
        require(seeds==([None] if m in ANALYTIC else list(SEEDS)),'seed coverage')
        entry = dict(seeds=seeds,history=subset[0]['history'],metrics={})
        for k in subset[0]:
            if k in ('method','seed','rule','history'):
                continue
            seq = [r[k] for r in subset]
            require(all(v is not None and np.isfinite(v) for v in seq),'missing aggregate metric '+k)
            entry['metrics'][k] = dict(mean=float(np.mean(seq)),minimum=min(seq),maximum=max(seq),values=seq)
        result[m+'/'+rule] = entry
    return result


def run(group,device,check_only=False):
    torch.set_num_threads(1)
    records = preflight(group)
    if check_only:
        print(json.dumps(dict(group=group,verified=len(records),runs=list(records),ready=True)),flush=True)
        return
    job = 'P04-dev-MFpanel-'+group
    rev = head()
    out = ROOT/'work/p04'/job
    require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0' and
            ROOT.name=='MCP-RL-p04-'+rev[:12] and out.with_suffix('.issued').read_text().strip()==rev,
            'unregistered runtime')
    if device=='cuda':
        require(torch.cuda.is_available(),'missing leased GPU')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    out.mkdir(exist_ok=False)
    try:
        meta = dict(id=job,group=group,source=rev,started=now(),pid=os.getpid(),
                    slots=os.getenv('W61_SLOTS'),protocol=RULE,device=device,
                    driver_sha=sha(__file__),binding_sha=sha(ref.__file__),
                    scorer_sha=sha(ev.__file__),p1_scorer_sha=sha(challenge.__file__),
                    roster_sha=ev.ROSTER,cache_sha=ev.PIN,p1_source_sha=challenge.PIN,
                    updates=0,new_physics=0,closed_loop=False,**FLAGS)
        save(out/'issued.json',dict(meta,inputs=records))
        nets = load(group,records,device)
        scores = {}
        for label,(net,m,s,h) in nets.items():
            save(out/'live.json',dict(id=job,phase='common65',active=label,completed=list(scores),at=now()))
            record = records[label]
            if group=='reference':
                src = out/'readouts'/label
                src.mkdir(parents=True)
                raw,tables = ev.score(ref.CACHE,net,m,s,device,h)
                if 'weight_sha' in record:
                    raw['weight_sha'] = record['weight_sha']
                ev.write_score(src,raw,tables)
                del raw,tables
            else:
                src = Path(record['folder'])
                require(sha(src/'scores.json')==record['original_scores_sha'],'MF original score drift')
            scores[label] = verified_scores(src,m,s,h,record.get('weight_sha'))
            record.update(score_source=str(src),scores_sha=sha(src/'scores.json'),rescored=group=='reference')
            print('common65',label,record['scores_sha'],flush=True)
        save(out/'live.json',dict(id=job,phase='P1',completed=list(scores),at=now()))
        p1 = p1_report(out,nets,device)
        rows = metrics(nets,scores,p1)
        summary = aggregate(rows)
        table(out/'metrics.csv',rows)
        save(out/'aggregates.json',summary)
        require(sha(ref.CACHE/'manifest.json')==ev.PIN and sha(challenge.FROZEN/'summary.json')==challenge.PIN,
                'roster changed during scoring')
        live = dict(id=job,phase='complete',completed=list(scores),at=now())
        save(out/'live.json',live)
        files = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
        peak = torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
        result = dict(meta,ok=True,passed=False,finished=live['at'],inputs=records,
                      runs=len(nets),method_rules=len(summary),peak_gpu_mib=peak,per_seed=rows,
                      R1_R2_rescored=len(nets) if group=='reference' else 0,
                      R1_R2_reused=0 if group=='reference' else len(nets),P1_scored=len(nets),
                      P1_branches=64,P1_probes=challenge.PROBES,P1_candidates=549,
                      P1_truth_sha=p1['artifacts']['truth.csv'],P1_branches_sha=p1['artifacts']['branches.csv'],
                      artifacts=files)
        save(out/'summary.json',result)
        save(out/'receipt.json',dict(id=job,group=group,source=rev,ok=True,proof=str(out/'summary.json'),
                                     sha256=sha(out/'summary.json'),files=files,updates=0,new_physics=0))
        print(job,'complete',len(nets),len(rows),'peak_mib',peak,flush=True)
    except BaseException:
        save(out/'interruption.json',dict(id=job,at=now(),error=traceback.format_exc(),ok=False,**FLAGS))
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=GROUPS)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--check',action='store_true',help='Read-only source and completion checks')
    args = parser.parse_args()
    run(args.group,args.device,args.check)
