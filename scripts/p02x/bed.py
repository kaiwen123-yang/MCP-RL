"""Physical diagnostics for the second P02 bed. Original registered gates remain unchanged."""
import json,sys
import numpy as np
from .resident import DATA,read,PLAN
from .m1 import audit,errors
from .storage import check

def receipt(name):
    return read(DATA/(name+'.json'))

def metric(a,b):
    def ar(x):return {k:np.array(x[k]) for k in ('raw_peak_N','peak_N','curve_N','impulse_Ns')}
    delta=errors(ar(a),ar(b))
    return dict(relative=delta,passed=bool(a['loaded'] and b['loaded'] and
          all(t is not None and t<=.05 for vs in delta.values() for t in vs)))

def compare():
    spec=read(PLAN/'bed-repair.json')['tasks'];summary={};checks={}
    for k,v in spec.items():
        if v['mod']!='mpm' or k not in spec['L1R_boundary']['after']:continue
        x=receipt(k)
        summary[k]={key:x[key] for key in ('initial','coverage','datum','peak_N','impulse_Ns','loaded','metrology','pause_force_max_N')}
    for dx in (4,2):
        get=lambda h:receipt(f'L1R_dx{dx}_w6' if h==2 else f'L1R_dx{dx}_depth{h}')
        for i,j in [(2,3),(3,4),(4,6),(6,8)]:
            checks[f'dx{dx}_d{i}_d{j}']=metric(get(i),get(j))
    for t in ('time','phase'):
        checks[t]=metric(receipt('L1R_'+t),receipt('L1R_dx4_w6'))
    blank=receipt('L1R_unloaded')
    no_load=bool(np.max(np.abs(blank['curve_N']))<1.e-5 and max(blank['raw_peak_N'])<1.e-5 and max(blank['pause_force_max_N'])<1e-5)
    fixed=[x for x in summary.values() if x['initial']=='geostatic' and x['coverage']=='cell' and x['datum']=='fixed']
    first=max(x['metrology'][0]['last4ms_vmax_m_s'] for x in fixed)
    rest=max(x['metrology'][1]['last4ms_vmax_m_s'] for x in fixed)
    good=all(t['passed'] for t in checks.values()) and no_load and all(x['loaded'] for x in fixed)
    return dict(ok=True,passed=bool(good),no_load=no_load,initial_tail_vmax_m_s=first,second_tail_vmax_m_s=rest,
        comparisons=checks,physical=summary,calibrated=False,prior_gate_unchanged=True)

def matrix():
    rows=[receipt(f'L1R_dx{d}_w{w}') for d in (4,2,1) for w in (6,10,16)]
    check(all(x['initial']=='geostatic' and x['coverage']=='cell' and x['datum']=='fixed'
              and x['grid_shift']==0 and x['dt_scale']==1. for x in rows),'nonidentical displacement')
    x=audit(rows)
    x['protocol']='geostatic + cell envelope, frozen absolute datum'
    x['scope']='numerical DP convergence only'
    return x
def particle():
    tasks=read(PLAN/'contact-repair.json')['tasks']['L1C_assess']['after']
    data={k[4:]:receipt(k) for k in tasks}
    check(all(t['contact']=='particle' for t in data.values()),'probe contact')
    no_load=max(data['blank']['raw_peak_N']+data['blank']['pause_force_max_N'])<1e-5
    tests=[('half_dt','dx4'),('phase','dx4'),('dx4','dx4_ppc8'),('dx2','dx2_ppc8'),('dx1','dx1_ppc8'),
           ('dx4','dx2'),('dx2','dx1'),('dx4_ppc8','dx2_ppc8'),('dx2_ppc8','dx1_ppc8'),('dx2_depth6','dx2_depth8')]
    rows={a+'-vs-'+b:metric(data[a],data[b]) for a,b in tests}
    return dict(ok=True,passed=no_load and all(r['passed'] for r in rows.values()),no_load=no_load,
        comparisons=rows,unloaded=[k for k,x in data.items() if k!='blank' and not x['loaded']],
        impulse_Ns={k:x['impulse_Ns'] for k,x in data.items()},m1=False,calibrated=False,
        scope='6D sensitivity only, no substitution for the full crossing of widths and resolutions')

def crossing():
    from .resident import ROOT
    from .ladder import sha
    cfg=read(PLAN/'crossing-repair.json')
    d=ROOT.parent/('MCP-RL-p02x-'+cfg['inherited_source'][:12])/'work/p02x'
    check(read(d/'graph.json')['sha']==cfg['inherited_source'],'contact source')
    rows=[]
    for key,expected in cfg['reuse'].items():
        f=d/(key+'.json')
        check(sha(f)==expected==read(d/'state.json')['tasks'][key]['sha256'],'6D receipt changed')
        rows.append(read(f))
    rows.extend(receipt(f'L1X_dx{dx}_w{w}') for dx in (4,2,1) for w in (10,16))
    check(all(x['initial']=='geostatic' and x['coverage']=='cell' and x['datum']=='fixed'
             and x['contact']=='particle' and x['points_per_cell']==8 and x['dt_scale']==1.
             and x['grid_shift']==0. for x in rows),'heterogeneous M1')
    result=audit(rows)
    result.update(reused=cfg['reuse'],new_runs=6,calibrated=False,original_gate_unchanged=True,
                  scope='M1 numerical matrix with particle-normal projection and 8 points/cell; inspect boundary separately')
    return result

def sensitivity():
    from .resident import ROOT
    from .ladder import sha
    cfg=read(PLAN/'crossing-repair.json')
    d=ROOT.parent/('MCP-RL-p02x-'+cfg['inherited_source'][:12])/'work/p02x'
    checks={}
    for dx in (4,2):
        key=f'L1C_dx{dx}_ppc8'
        f=d/(key+'.json')
        check(sha(f)==cfg['reuse'][key],'inherited state')
        for v in ('time','phase'):
            checks[f'dx{dx}_{v}']=metric(receipt(f'L1X_dx{dx}_{v}'),read(f))
    checks['dx2_d6_d8']=metric(receipt('L1X_dx2_d6'),receipt('L1X_dx2_d8'))
    return dict(ok=True,passed=all(x['passed'] for x in checks.values()),comparisons=checks,calibrated=False)

if __name__=='__main__':
    print(json.dumps({'matrix':matrix,'compare':compare,'particle':particle,'crossing':crossing,'sensitivity':sensitivity}[sys.argv[1]](),allow_nan=False))
