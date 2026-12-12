"""Render the local, compact independent replay manifest."""
from pathlib import Path
import csv,json,hashlib,collections
base=Path(__file__).resolve().parent
d=json.loads((base/'反馈重建.json').read_bytes())
assert d['program_sha256']==hashlib.sha256((base/'audit_closed.py').read_bytes()).hexdigest()
ok=[x for x in d['records'] if x.get('verified')]
errors=[x for x in d['records'] if not x.get('verified')]
active=[x for x in ok if x['method']!='native']
lineage=[x for x in ok if x.get('policy')]
gates=[dict(id=x['id'],method=x['method'],**q) for x in ok for q in x['gate']['opportunities']]
act=[dict(id=x['id'],method=x['method'],source=x['policy']['source'],**q) for x in lineage for q in x['policy']['rows']]
def export(file,rows):
    if not rows:return
    with (base/file).open('w',encoding='utf-8-sig',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
export('候选时钟.csv',gates);export('策略事件对照.csv',act)
text=[]
def add(x=''):text.append(x)
def fmt(x):
    if x is None:return '—'
    if isinstance(x,bool):return str(int(x))
    if isinstance(x,float):return f'{x:.5g}'
    return str(x)
def table(head,rows):
    if not rows:return
    def line(row):
        assert len(row)==len(head)
        add('| '+' | '.join(map(fmt,row))+' |')
    line(head);line(['---']*len(head))
    for row in rows:line(row)
    add()
def key(x):return x['id'].replace('P04-dev-','').replace('/short_brake-',' / ')
def nsum(k):return sum(x['negative_controls'][k] for x in active)
def opportunities(x):
    g=x['gate'];v=g['opportunities']
    return [g['eligible'],g['blocked_in_replay'],g['actually_vetoed'],g['authorized_launches'],
            sum(e['model21'] and e['passed'] and e['raw201'] is False for e in v),
            sum(e['model21'] and not e['passed'] and e['raw201'] is True for e in v)]
add('# 力觉、MPC 与 PPO 联合调试的独立时序复核')
add()
add(f"本机报告从 {d['cutoff']} 起读取 D57，至 {d['finished']} 完成本次扫描。已核 {len(ok)} 条完整子分支，核验异常 {len(errors)} 条。尚未结束的父任务只取已写入父清单的完整结果。")
add()
tot=sum(sum(s['values'] for s in x['prediction']['channels'].values()) for x in active)
add(f"**结论。** {len(active)} 条启用估计器的子分支共 {sum(x['ready'] for x in active):,} 个实时预测拍。逐拍复算了 {tot:,} 个有值的浮点输出，按原文件比较的最大绝对差为 {max(x['prediction']['max_abs'] for x in active):.6g}。{len(ok)-len(active)} 条 native 分支保留无估计状态。全部核验通过的分支中，原生交接门未满足却起摆的次数为 {sum(x['gate']['bypassed'] for x in ok)}，禁令期新增起摆次数为 {sum(x['gate']['blocked_lifts'] for x in ok)}。")
add()
add('重建只用固定权重和已存历史，单个 CPU 线程，逐拍单样本。未调用控制器求解器、仿真、自主派发或训练接口。没有测量推理速度。每个分支独立初始化，重复使用同一父状态的结果不能当作独立样本。')
add()
add('## 1　实际读到的输入与时钟')
add()
add('先验证 history.npz 的 66 行与 approach/trajectory.npz 的结尾逐项一致，再按绝对拍拼接本分支 trajectory.npz。控制拍 k 的历史以 k−1 结束。第 i 行按顺序取 12 个关节角、12 个关节速度、i−1 拍已下发的 12 维位置目标和 3 维机身陀螺。第 k 拍最新位置目标因此是 k−2。日志里的姿态真值、接触、脚力、力计划、时长标签和当前命令均不进入重建的力估计器。')
add()
add('学生的解析残差从分支前第 66 拍用单位旋转初始化，再按 2 ms 时间步积分相邻陀螺。独立重建膝关节扭矩和垂向雅可比，按原规约用 0.02 的正则量计算单膝估计。PD9 在同一时钟对单膝结果取九拍均值。纯 temporal9 使用 9 帧输入与零值解析占位。归档网络按训练任务的权重、架构、回执与租约摘要绑定，独立加载到 CPU。')
add()
rows=[]
for x in active:
    c=x['source_clock'];z=x['prediction']
    rows.append([key(x),x['method'],x['origin'],'–'.join(map(str,c['obs_first'])),'–'.join(map(str,c['target_first'])),
         x['ready'],z['max_abs'],z['truth_mae_N'],z['truth_p95_N'],z.get('direct_history_digest'),z.get('direct_pd_digest')])
table(['父与方案','估计器','起始拍','首窗状态拍','首窗命令拍','预测拍数','回放最大差','力 MAE，N','力 P95，N','输入摘要相同','解析摘要相同'],rows)
add('回放最大差比较估计器与它自己的原始记录。力 MAE 及 P95 比较中位估计与同控制拍实测垂向力，两列不能互换。不同闭环会走出不同轨迹，只有共同轨迹适合直接比较估计误差。空白的输入摘要表示原运行版本没有保存对模型实参的独立摘要。')
add()
if any(x['mode']=='shadow' for x in active):
    add('## 2　影子模式、负对照和泄漏边界')
    add()
    table(['方案','状态相同','下发相同','物理力相同','会否决','实际否决'],[[key(x),x['shadow_matches_native_state'],x['shadow_matches_native_actions'],x['shadow_matches_native_fz'],
         x['gate']['blocked_in_replay'],x['gate']['actually_vetoed']] for x in active if x['mode']=='shadow'])
add(f"共做 {nsum('n')} 个截断与屏蔽探针，通过 {nsum('prefix_exact')} 个。每个探针只保留该决策之前的状态，清空最新一行不能使用的 k−1 拍命令，将其余非输入列置为无效值，再独立计算。下表故意给同一模型错位输入，比较四足中位估计中至少一足变化超过 10⁻⁶ N 的探针数。它检查时钟有辨识力，不把离线错位读数送回控制器。")
add()
table(['方案','探针','截断相同','命令提前一拍改变','传感提前一拍改变','命令推后一拍改变','命令提前最大差 N'],[[key(x),z['n'],z['prefix_exact'],z['command_one_newer']['changed'],z['sensor_one_newer']['changed'],z['command_one_older']['changed'],z['command_one_newer']['max_N']]
 for x in active for z in [x['negative_controls']]])
add('这些检查说明记录读数可以由规定的过去量解释。上一拍目标本身由带有力反馈的原生控制器产生，可能间接携带真实接触信息。上层策略和底层控制器还使用原生状态与力反馈。这里没有证明完全去除真实 GRF 的部署能力。')
add()
add('## 3　力估计是否真的被消费')
add()
add('按原生记录独立计算十个先决条件，包括载荷、残差、转移完成和到期。其后才可检查附加条件。连续 21 个 500 Hz 输出中，两只支持脚的中位数各不低于 20% 体重才通过附加检查。时点 k 的物理参考为原始 5 kHz 力的 [10k−201,10k)，包含 201 点。这里是交接前支撑脚门，和前一阶段触地后新摆双足的 10% 体重确认不同。')
add()
table(['方案','原生许可','按估计会否决','实际否决','实际起摆','估计过而物理未过','估计未过而物理过'],[[key(x),*opportunities(x)] for x in active])
add('“按估计会否决”是对同一条已观察轨迹的读数。只有实际启用附加否决的臂能够改变门，影子、传力和 MPC 单独干预臂不会因这列改变起摆。连续受阻的多个采样拍也不等于多个独立起摆事件。见[许可事件时钟](候选时钟.csv)。')
add()
for x in active:
    if 'CLshadowR-05/' in x['id']:
        for c in x['gate']['opportunities']:
            if c['would_veto']:
                add(f"父 05 的学生影子在第 {c['tick']} 拍，即放行后 {c['after_release_ms']} ms，遇到一次附加否决候选。支持足对为 FL、RR，阈值 {c['threshold_N']:.3f} N，估计最低 {c['estimated_min_N']:.3f} N，实测最低 {c['observed_min_N']:.3f} N。201 个物理点中有 {c['observed_short_samples']} 个点至少一脚不足。影子仍沿原逻辑起摆。")
                add()
table(['传力方案','引用估计的拍数','实际非零修正拍','估计不同元素','失鲜或非禁步拍','修正计算最大差 N'],
    [[key(x),z['references'],z['actual_nonzero'],z['model_mismatch'],z['ineligible_age_or_hold'],z['raw_delta_max_error_N']]
    for x in active if (z:=x.get('transfer'))])
table(['MPC 方案','引用次数','非零时点','改变的时域格数','首格最大调整 N','首拍时间戳'],
    [[key(x),z['references'],z.get('nonzero_times'),z.get('nonzero_stage_count'),z.get('first_stage_delta_max_N'),z.get('first_query_tick')]
    for x in active if (z:=x.get('mpc'))])
add('传力臂核对逐拍估计引用和原分配目标的双足差动。MPC 臂核对估计及前一拍 WBC 已解力，按第一、二格真实接触和所存修正记录重构线性项，要求所有其余列不变。未重新求解任何力优化问题。')
add()
if act:
    add('## 4　冻结 PPO 对垂向力通道的实际敏感度')
    add()
    add('按哈希读取实际 W62 策略权重，在记录的 217 维输入上独立复算输出。另核对机身与关节状态、上一目标、上一拍已解力以及当前的水平反力。仅将第 63、66、69、72 列的四脚垂向力与相反来源互换，保持其余 213 个输入逐值相同。原始力臂换成同拍估计，估计臂换成同拍实测。比较输出参数和按 2 ms 向上取整的理论最早交接拍，不重跑后续轨迹。')
    add()
    table(['方案','实际力来源','复算决策','连续量改变','模式翻转','最早交接拍改变','最大位置或高度差 mm','最大时长差 ms'],
        [[key(x),q['source'],q['actions'],q['changed_in_place'],q['mode_flips'],q['different_earliest_tick'],q['largest_shift_mm'],q['largest_dt_ms']] for x in lineage for q in [x['policy']]])
    add(f"已核 {len(act)} 次决策。仅换垂向力后有 {sum(x['mode']!=x['alternative_mode'] for x in act)} 次模式翻转，{sum(x['earliest_clock_ticks']!=x['alternative_clock_ticks'] for x in act)} 次理论最早交接拍发生变化。真实起摆还取决于下一时刻的接触条件。该诊断不能当作新轨迹的成功率。见[逐策略事件](策略事件对照.csv)。")
    add()
add('## 5　截面和可复算性')
add()
table(['执行任务','冻结树','租约','父状态','已登记子结果','当前活动'],[[q['job'],q['revision'].replace('MCP-RL-p04-',''),q['lease'],q['state'],q['sealed'],q['active']] for q in d['jobs']])
for q in d['jobs']:
    if q.get('incomplete'):add('未覆盖完整窗口，单列原记录 '+q['job']+' '+', '.join(q['incomplete']))
for e in errors:add('核验异常 '+e['id']+' '+e.get('error','不满足一致性检查').splitlines()[-1])
add()
add('[回放清单与误差](反馈重建.json) · [只读复核程序](audit_closed.py) · [本地制表程序](report.py)')
add()
add('在本目录运行 python -B audit_closed.py --all 可从仍保有原件的执行树全量重算，随后运行 python -B report.py 更新本地报告。省略 --all 时，未改变的完整结果按文件摘要复用。程序保留原始状态，读取结束时点可能因分支位置相差数秒。')
(base/'闭环力觉输入复核.md').write_text('\n'.join(text)+'\n',encoding='utf8')
