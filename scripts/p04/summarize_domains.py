"""Rebuild paired domain tables from the compact physical audit in this checkout."""
from pathlib import Path
import json,statistics as st,csv
ROOT=Path(__file__).resolve().parents[2]
dst=ROOT/'results/terrain_memory/p04/domains'
def export(file,rows):
    with (dst/file).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def main():
    file=dst/'replay.json'
    x=json.loads((file if file.exists() else dst/'audit.json').read_bytes())
    assert len(x['rows'])==12 and x['planned_branches']==24 and not x['issues']
    pairs=[];branches=[]
    for row in x['rows']:
        d=row['domain'];i=d['parent']
        assert row['pair_verified'] and row['prefix_verified'] and row['physical_effect_verified']
        a,b=row['branches']
        assert a['arm']=='ppo_pd9_prep' and b['arm']=='ppo_student_prep'
        meta=dict(parent=i,tier=d['tier'],source_group=d['source_group'],route=d['route'],
            medium_at_entry=d['medium'],yaw_rad=d['yaw_rad'],vy=d['vy_m_s'],load_kg=d['load_kg'],
            lever_x=d['load_offset_body_m'][0],lever_y=d['load_offset_body_m'][1],lever_z=d['load_offset_body_m'][2],
            hard_mu=d['hard_mu'],soft_mu=d['soft_mu'],specimen=d['specimen'])
        diff=row['paired']['differences']
        for r in (a,b):
            assert r['completed'] and not r['hard']['bad_ticks'] and not r['default_lift_ticks']
            physics=r['physics']
            assert physics['assigned_medium_observed']
            branches.append(dict(**meta,arm=r['arm'],success=r['success'],steps=r['physical_steps'],
                received_ticks=r['received_ticks'],hard_rows=r['hard']['rows'],min_input_margin_rad=r['input_margin_rad'],
                proposals=r['commits'],lift_count=r['lift_count'],pending=len(r['pending_commits']) if isinstance(r['pending_commits'],list) else r['pending_commits'],
                fn_verified=r['policy']['verified'],progress_m=r['directed_progress_m'],work_J=r['work_J'],peak_force_N=r['peak_force_N'],
                slip_m=r['slip_m'],end200_mean_v_m_s=r['end200_mean_v_m_s'],xml=row['entry']['xml'],
                hard_contact_mu_error=physics['hard_contact_mu_error'],hard_contacts=physics['actual_hard_contacts'],
                moving_soft_samples=physics['moving_soft_foot_samples'],peak_tangent_effect_N=physics['difference_from_original_mu_N'],
                max_wrench_error_N=physics['force_error_N'],max_torque_error_Nm=physics['torque_error_Nm'],
                force_law_error_N=physics['soft_force_law_error_N'],physical_sha=physics['substeps_sha256']))
        pairs.append(dict(**meta,first_control_ms=diff['u']['first_ms'],first_force_ms=diff['force']['first_ms'],
            analytic_success=a['success'],student_success=b['success'],analytic_m=a['directed_progress_m'],student_m=b['directed_progress_m'],
            delta_mm=1000*(b['directed_progress_m']-a['directed_progress_m']),analytic_work_J=a['work_J'],student_work_J=b['work_J'],
            delta_J=b['work_J']-a['work_J'],delta_slip_mm=1000*(b['slip_m']-a['slip_m']),delta_peak_N=b['peak_force_N']-a['peak_force_N']))
    export('branches.csv',branches);export('pairs.csv',pairs)
    titles=['固定名义条件','力觉训练参数边际内插','未见组合']
    lines=['# 实际物理域随机化','',
       '12 个配对场景，24 条闭环分支。四个名义场景使用同一初始来源，另有八个独立抽样的起点。材质按禁步切点标注；路径中途还可能进入另一种地面。两臂均使用冻结 PPO、逐步授权和载荷预备，只改变解析或学习估力。','',
       '每个对照保持相同初态、域抽样和命令。下表差值均取学生减解析。机械功取实际执行轨迹的绝对功，不能直接等同电池能耗。','',
       '| 条件 | 解析通过 | 学生通过 | 推进差均值 mm | 推进差中位 mm | 学生推进较远 | 绝对功差均值 J |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for i,title in enumerate(titles):
        part=pairs[i*4:i*4+4];dx=[z['delta_mm'] for z in part]
        lines.append(f"| {title} | {sum(bool(a['analytic_success']) for a in part)}/4 | {sum(bool(a['student_success']) for a in part)}/4 | {st.mean(dx):+.2f} | {st.median(dx):+.2f} | {sum(v>0 for v in dx)}/4 | {st.mean(z['delta_J'] for z in part):+.3f} |")
    lines+=['','## 每对的执行差异','',
        '| 父 | 行进方向 | 切点 | 载荷 kg | 摩擦系数 | 首次命令差 ms | 首次实测力差 ms | 解析 m | 学生 m | 差 mm | 功差 J |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        lines.append(f"| {p['parent']:02d} | {p['route']} | {p['medium_at_entry']} | {p['load_kg']:.3f} | {p['hard_mu']:.3f} | {p['first_control_ms']:.1f} | {p['first_force_ms']:.1f} | {p['analytic_m']:.5f} | {p['student_m']:.5f} | {p['delta_mm']:+.2f} | {p['delta_J']:+.3f} |")
    lines+=['','新组合中，08 号父对推进差均值的影响最大，代价是更高的机械功。该组没有观察到学生稳定超过解析对照。即使单项数值在训练范围内，R1 保留的训练时刻也从未出现全刚地足下掩码。各组只刻画这批开发条件。','',
          f"原生轨迹合计 {sum(r['steps'] for r in branches):,} 个 0.2 ms 子步，核验 {sum(r['hard_rows'] for r in branches):,} 行硬约束及 {sum(r['fn_verified'] for r in branches)} 次 PPO 输入。逐步授权检查没有未绑定的起摆。负载采用实际施加的重力和力矩，不改变机身惯量。摩擦分别核刚地实际接触与软地施力。",'',
          '[12 对原值](pairs.csv) · [24 支物理样本](branches.csv) · [域参数声明](../../../../scripts/p04/closed_domains.json) · [抽样范围证据](../../../../scripts/p04/DOMAIN_EVIDENCE.md) · [独立审计](audit.json)']
    if file.exists():lines+=['','[权重重放与物理审计](replay.json)']
    (dst/'README.md').write_bytes(('\n'.join(lines)+'\n').encode())
    print(len(branches),'branches',len(pairs),'pairs, replay',x['replay'])
if __name__=='__main__':main()
