"""Local consistency and effect checks on the archived P07 evidence, no D57 access."""
from pathlib import Path
import collections as co
import csv,json
import numpy as np

D=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/cause'
def table(p):
    with (D/p).open(encoding='utf8')as f:return list(csv.DictReader(f))
def col(rows,k):
    return np.array([float(r[k]) if r[k] else np.nan for r in rows])
def median(rows,k):return np.nanmedian(col(rows,k))
def validate():
    failures=table('fall/paired.csv')
    controls=table('fall/drifts.csv')
    docs=table('fall/windows.csv')
    contacts=table('fall/contacts.csv')
    old={r['id']:r for r in table('../review/falls.csv')}
    assert len(failures)==367 and len(controls)==1111 and len(docs)==7777 and len(contacts)==31430
    assert {r['id']for r in failures}==set(old)
    assert sum(len(r['pass_seeds'].split())for r in failures)==1308
    pool={r['id']:r for r in controls}
    for r in failures:
        assert r['signature']==old[r['id']]['command_sha']
        assert r['pass_seeds']==old[r['id']]['pass_seeds']
        refs=[pool[s+'-'+r['id'].split('-',1)[1]]for s in r['pass_seeds'].split()]
        assert all(t['kind']=='pass' and t['signature']==r['signature'] for t in refs)
        for k in ('d_f_pos','d_ftau_thigh','d_fraction','stride_delta_speed','d_f_tracking'):
            assert abs(float(r['pass_'+k])-median(refs,k))<2e-8
    for t in controls:
        d=lambda k:float(t[k])
        assert abs(d('d_fraction')-sum(d('part_'+k)for k in ('front','rear','cop')))<1e-6
        assert abs(d('d_f_pos')-sum(d('d_f_'+k)for k in ('tracking','goal','orientation','com')))<1e-6
        assert abs(d('d_fVerticalT')-d('qtorque_arm')-d('qtorque_force'))<1e-6
    for k in ('d_f_pos','d_ftau_thigh','d_f_tracking','stride_delta_speed'):
        assert (col(failures,k)<col(failures,'pass_'+k)).all()
    for k in ('d_f_pos','d_r_pos','d_ftd_pos','d_fraction','part_front','part_rear','part_cop',
              'd_f_tracking','d_f_orientation','d_f_goal','d_f_com','d_fu_thigh','d_fq_thigh',
              'd_ftau_thigh','d_fVerticalT','qtorque_arm','qtorque_force','stride_net_m'):
        print(k,round(np.mean(col(failures,k)),7),round(np.mean(col(failures,'pass_'+k)),7))
    others=table('fall/same-seed.csv')
    assert len(others)==319
    assert sum(col(others,'d_f_pos')<col(others,'ref_d_f_pos'))==313
    assert sum(col(others,'stride_delta_speed')<col(others,'ref_stride_delta_speed'))==309
    signs=table('fall/first-signs.csv')
    f=[r for r in signs if r['kind']=='fall']; s=[r for r in signs if r['kind']=='pass']
    assert len(f)==367 and len(s)==744
    assert np.all(col(f,'arm20')<col(f,'pitch2'))
    for k in ('arm20','tau2','pitch2','arm20_n15','arm20_n21','arm20_n25'):
        print(k,median(f,k),sum(col(f,k)<=2000),sum(col(s,k)<=2000))
    cross=table('fall/switch.csv')
    assert len(cross)==72*8
    assert all(float(r['fu_thigh'])>0 for r in cross if int(r['from_ms'])==800)
    assert all(float(r['f_target'])<0 for r in cross if int(r['from_ms'])==1200)
    probes=table('policy/thigh.csv')
    assert len(probes)==2202 and np.all(col(probes,'foot_x_mm_D')<0)
    past=table('policy/history-thigh.csv')
    assert len(past)==367 and np.all(col(past,'dx_mm_F')>0)
    assert sum(col(past,'dx_mm_D')>0)==364
    for k in ('input_rad_F','dx_mm_F','dx_mm_S','original_drift_mm_F','replaced_drift_mm_F'):
        print(k,median(past,k))
    q=table('brake/cases.csv')
    assert len(q)==221 and sum(col(q,'com_over'))==166
    assert sum((col(q,'com_over')==0)&(col(q,'peak_body_without_rot')<=.05))==55
    budgets=table('brake/balance.csv')
    assert len(budgets)==884
    for k in ['event','first100','second100','straddle']:
        z=[r for r in budgets if r['window']==k]
        assert len(z)==221
        assert np.max(abs(col(z,'along_delta_fz_history')+col(z,'along_delta_lever_height')-col(z,'along_delta_vertical')))<1e-5
        print(k,sum(abs(col(z,'along_delta_fz_history'))>abs(col(z,'along_delta_lever_height'))))
    samples=table('brake/instant.csv')
    assert len(samples)==2210
    for axis in 'xy':
        a=col(samples,'a'+axis);b=col(samples,'observed_a'+axis)
        print(axis,np.median(abs(a-b)),np.corrcoef(a,b)[0,1])
    per=[]
    for r in q:
        v=[t for t in samples if t['id']==r['id']and int(t['ms'])>=100]
        assert len(v)==5
        torque=[np.median(abs(col(v,k+'_y')))for k in ('abd','thigh','calf')]
        per.append((r['mode'],float(r['com_vy'])*np.mean(col(v,'abd_y'))<0,torque[0]>max(torque[1:])))
    print(co.Counter((m,bool(u))for m,u,_ in per))
    assert sum(z for _,_,z in per)==200 and sum(u for m,u,_ in per if m=='late_first_low')==65
    view=json.loads((D/'index.html').read_text('utf8').split('<script id="data" type="application/json">')[1].split('</script>')[0])
    assert len(view)==588 and set(x['id']for x in view)==set(old)|{r['id']for r in q}
    assert all(len(x['t'])==len(x['y']) and all(len(g)==2 and len(g[0])==len(g[1])==13 for g in x['y']) for x in view)
    print('P07 whole-body and policy checks passed')
if __name__=='__main__':validate()
