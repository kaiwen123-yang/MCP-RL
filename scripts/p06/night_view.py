"""Offline, self-contained data + sibling MP4s. Rebuild after night_gait.py, board.py and prefix_audit.py."""
from pathlib import Path
import json,csv,statistics
base=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06'
out=base/'night'
def load(f):
    with f.open(encoding='utf-8-sig')as a:return list(csv.DictReader(a))
def read(f):return json.loads(f.read_bytes())
gait=load(out/'gait.csv')
native=[r for r in load(out/'native.csv')if r['phase']=='A'and int(r['parent'])in (5,49,93,96) and r['arm']in ('base','early_fixed','early')]
prefix=[r for r in load(out/'prefix.csv')if r['phase']=='A'and int(r['parent'])in (5,49,93,96) and r['arm']in ('base','early_fixed','early') and r['target']in ('0.6','0.7','0.8')]
assert len(native)==24 and len(prefix)==72 and all(v['hit']=='1'for v in prefix)
force=load(base/'force.csv')
ff={}
for model in ('plain','age','blend','joint'):
    for rule in ('persist6','adaptive','raw50','pd9'):
        for domain in ('clean','lag6','gap12','mixed5'):
            rows=[r for r in force if r['id'].startswith('S6-cross-'+model+'-')and r['rule']==rule and r['domain']==domain]
            assert len(rows)==3
            ff[model+rule+domain]={k:statistics.mean(float(r[k])for r in rows)for k in ('verified','before','late','force')}
b=read(base/'snapshot.json')
x=dict(when=b['at'][:16].replace('T',' '),gait=gait,pairs=native+prefix,force=ff)
page=r'''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>停得稳，再迈步 · P06 五线复核</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f8;color:#142a3c;margin:0;font:16px/1.65 "Microsoft YaHei UI","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main,header div{max-width:1180px;padding:0 24px;margin:auto}header{background:#10283a;color:white;padding:34px 0 40px}header p{color:#c9dae6;max-width:940px}header small{color:#7be1cc;font-weight:bold;letter-spacing:1px}h1{font-size:clamp(28px,4vw,43px);margin:10px 0;line-height:1.35;letter-spacing:.2px}
h2,h3{line-height:1.45;margin:0 0 14px}h2{font-size:24px}h3{font-size:18px}p{margin:9px 0}a{color:#006866;text-underline-offset:4px}header a{color:#a4e5dc;margin:4px 18px 4px 0;display:inline-block}
section,article{padding:25px;border-radius:16px;background:white;border:1px solid #dde5e9;margin:19px 0}section small,article small,.sub{font-size:14px;color:#526b78}.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}.two article{margin:0}
strong{color:#08655d}button,select{font:inherit;font-size:14px;font-weight:bold;color:#1e384b;background:#f4f7f8;border-radius:8px;border:1px solid #c5d2db;padding:8px 12px;cursor:pointer;max-width:100%}
button:hover,button.on{background:#0b635c;color:white;border-color:#0b635c}.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:14px 0}
video{display:block;width:100%;max-height:620px;border-radius:10px;background:#0f2031}.videogrid{display:grid;grid-template-columns:minmax(0,2fr) minmax(248px,.85fr);gap:24px;align-items:start}aside{padding-top:8px}
table{border-collapse:collapse;font-size:15px;white-space:nowrap;min-width:100%;text-align:right}td,th{padding:10px 13px;border-bottom:1px solid #e3eaed}th{font-size:14px;color:#425e70;background:#f3f8fa}td:first-child,th:first-child{text-align:left}
tr:last-child td{border-bottom:0}.wrap{max-width:100%;overflow:auto;margin:15px 0 10px}.call{padding:14px 18px;background:#eff8f5;border-left:4px solid #098378;margin:14px 0 0}.warn{background:#fdf5e8;border-color:#d99937}footer{padding:18px 0 40px;color:#526b78}
.bar{display:flex;align-items:center;justify-content:space-between;min-width:90px;gap:7px}.bar i{height:8px;min-width:42px;flex-grow:1;border-radius:4px;background:linear-gradient(90deg,#219589 var(--v),#e8f0f3 var(--v))} .bar b{min-width:30px} .mark{color:#986021} a:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #dc9327}
@media(max-width:840px){.videogrid,.two{grid-template-columns:1fr}section,article{padding:16px}main,header div{padding:0 12px}aside{padding-top:0}h2{font-size:21px}td,th{padding:9px 8px}}
</style>
<header><div><small id="time"></small><h1>停得稳，再迈步</h1><p>这次较可靠的改进，是从首次摆动就开始减速，不等地表变化信号。让力觉模型知道读数有多旧，也改善了延迟下的判断。两项结果分别来自整机控制和离线回放，仍需在同一个控制器中比较。</p>
<nav><a href="#video">看动作</a><a href="#joint">换对照组</a><a href="#walk">看六组训练</a><a href="#force">看延迟</a><a href="#soil">看两项材料研究</a></nav></div></header>
<main><section id="video"><h2>先看六段原速回放</h2><div class="row" id="list"></div><div class="videogrid"><video id="player" controls playsinline preload="metadata"></video>
<aside><h3 id="which"></h3><p id="explain"></p><div class="row"><button id="cue">跳到关键动作</button><button id="slow">四分之一速</button></div><p class="sub">画面由原始关节姿态重建，地面仅作参照。右上角显示距放行的时间。横条依次是左前、右前、左后、右后足近 40 ms 的峰值。失败后停在最后一帧。</p><a id="open">单独打开本段 MP4</a></aside></div></section>
<section id="joint"><h2>01　联合控制  /  哪一步带来了改进</h2>
<p>从首摆介入，同时去掉材质筛选后能改善多少，再加网络调节还能多得多少？用相同起点试三种方案。提前固定和提前自适应都保留原来的力觉模型。</p>
<div class="row"><label>起点 <select id="id"><option value="49">49 · 原有难例</option><option value="5">05 · 原有难例</option><option value="93">93 · 新偏载</option><option value="96">96 · 低摩擦偏载</option></select></label>
<select id="card" aria-label="停车时长"><option value="hidden_hold">长停 1.5 秒</option><option value="short_brake">短制动 0.5 秒</option></select>
<select id="dist" aria-label="计分窗口"><option value="full">按原考核</option><option value="0.6">同走 0.6 米</option><option value="0.7">同走 0.7 米</option><option value="0.8">同走 0.8 米</option></select></div>
<div class="wrap" id="paired"></div><p class="sub" id="unit"></p><div class="call" id="delta"></div>
<p class="sub">补充对照登记 6 个起点，94 和 99 在进场时中断。可配对的 4 个起点各有两种停长。等距离是事后复算，按首次达到指定净位移计，时间分辨率 2 ms。</p></section>
<section><h2>最大力已经从刚落地的脚转到承重的脚</h2><a href="peak-context.png"><img style="width:100%;height:auto" src="peak-context.png" alt="触地前十毫秒峰值中位数从约 320 牛降至约 79 牛。93 号左前足在支撑期仍出现尖峰。"></a><p class="sub">93 号左前足的 20 ms 最大冲量，整段比较时 3.013 降至 3.003 N·s。但在放行后 1.88 至 2.00 秒看同一段承重，2.966 升至 3.003 N·s。两次全程最大值来自不同时间。</p></section>
<section id="walk"><h2>02　步态  /  走完和走对差在哪</h2><p>每格满分 320。最终通过要求走完、停稳、按指令恢复速度和位移，并且放行后 1 秒内两对对角脚有序交替承重。</p>
<div class="row"><select id="group" aria-label="步态时序"><option value="now">立刻反向转弯</option><option value="lag30">晚 600 毫秒转</option><option value="straight">不再转向</option></select><select id="metric" aria-label="判据"><option value="exchange_joint">全部通过</option><option value="full">走完 12 秒</option><option value="dense_settled">走完且在放行前停稳</option><option value="post_switch">放行后有序换支</option><option value="directed_dense_joint">满足运动与停稳条件</option></select></div>
<div class="wrap" id="gait"></div><p class="sub" id="coverage"></p>
<div class="call">7811 只加预测，立刻转向时 318/320。相同方法在 7815、7816 都为 0/320。四个零分种子都有很强的两拍来回摆动，约 96% 至 99% 的关节目标变化能量集中在 25 Hz。具体原因还需对照。</div></section>
<section id="force"><h2>03　力觉  /  信号来晚了，怎样认出脚已踩稳</h2>
<p>每列都是同一批 560 个已有事件。承重必须真实持续，判定不能早报，最多迟 10 ms。分数为三个训练种子的平均通过数。解析方法的对照结果列在末行。</p>
<div class="row"><select id="rule" aria-label="确认读法"><option value="persist6">连续四拍确认</option><option value="adaptive">按信号年龄缩短等待</option><option value="raw50">首拍达到阈值</option></select></div><div id="timing" class="wrap"></div>
<a href="timing.png"><img style="width:100%;height:auto" src="timing.png" alt="辅助预测步态的换支通过率随种子变化，力觉的两种等待规则在不同延迟上表现不同。"></a><div class="call warn">连续四拍确认时，额外延迟 12 ms 的 70 个起点都从时间信息中获益。再叠加解析融合，只有 7 个起点进一步提高。另一个困难正负例测试中，模型漏判仍多。判断时机更准，不能直接换算成机器人任务成功率。</div></section>
<div class="two" id="soil"><article><h2>04　整机的地面记忆</h2><p>12 个起点，11 个能进入对照，44 条分支都通过。关闭记忆也能通过。加入历史后，11 组里 8 组滑移下降，配对中位差约 −0.77 mm。</p><p>8,818 个格子输入里的采样间隔全为 0。网络看到当前踩踏过程和累积形变。下一步要独立读取上一段曲线，分别比较记对、记错、没记。</p></article>
<article><h2>05　GPU 两块地面回访</h2><p>在极端材料上，第四次接触能选到接近最佳动作的比例从 40.6% 提高到 54.3%，超过 110 N 的比例也从 1.92% 升到 3.31%。把两个位置的历史调换，超限升至 11.09%。</p><p>这项简化试验说明位置和风险都很重要。要先约束超限，再比较动作效果。110 N 仅是材料试验条件。</p></article></div>
<footer>仅 D57 仿真及记录回放。机械功是关节绝对机械功。<br><a href="gait.csv">步态数据</a>　<a href="native.csv">逐分支记录</a>　<a href="prefix.csv">同距离核对</a>　<a href="../force.csv">力觉数据</a>　<a href="entry.csv">未进场记录</a>　<a href="https://github.com/kaiwen123-yang/MCP-RL/tree/p06-scale-20261213/results/terrain_memory/p06/night">GitHub 报告</a></footer></main>
<script>
const D=DATASET, by=id=>document.getElementById(id),v=by('player'),val=id=>by(id).value;
by('time').textContent='MPC + RL     /     D57 仿真     /     '+D.when+' 北京时间';
const films=[
 ['49','49 长停',5.05,'看右上角最后 0.3 秒','第五摆才开始减速，机身最终下沉到 15.5 cm，触地峰值 451.55 N。下排两种提前方案都维持在约 28 cm。'],
 ['05','05 短停',2.52,'看左上角前冲下沉','原力觉控制触发终止。增加受限转移后能走完，但有更大的触地峰值。下排从第一次摆动就开始减速。'],
 ['new','93 和 96',2.2,'看上排约 2.46 秒的读数','动作从画面上难以分辨。93 号短停的左前足瞬时冲击反增 40.58 N，20 ms 冲量却稍低。差异需用 5 kHz 原始力判断。'],
 ['walk','四种训练',2.45,'先看停车，再看有没有换支','相同的停走要求下，左上停得稳，未出现合格交替。右边两组恢复后会换脚，但停令末段速度超限。左下两关都过。'],
 ['direct','直行失稳',4.83,'看左上约 5.22 秒的失稳','7813 的 333 号组合扰动，辅助预测策略放行时不再转向，约 2.22 秒后触发跌倒判据。同一权重另两次转向都走完。相机跟随各组机身，比较姿态。'],
 ['turn','转向侧翻',4.92,'看左上在第 5.36 秒的侧翻','同一策略改变转向时机时结局不同。放行前这三次已有毫米至厘米级位置差。下一次要先保存同一静止状态，再分支比较。']];
let film=0;
function load(i){film=i;const f=films[i];v.src=by('open').href='replay-'+f[0]+'.mp4';by('which').textContent=f[3];by('explain').textContent=f[4];v.playbackRate=1;by('slow').textContent='四分之一速';Array.from(by('list').children).forEach((b,k)=>b.className=k===i?'on':'')}
films.forEach((f,i)=>{let b=document.createElement('button');b.textContent=f[1];b.onclick=()=>load(i);by('list').append(b)});load(0);
by('cue').onclick=()=>{v.currentTime=films[film][2];v.play()};by('slow').onclick=()=>{v.playbackRate=v.playbackRate===1?.25:1;by('slow').textContent=v.playbackRate===1?'四分之一速':'恢复原速'};
function table(id,labels,rows){by(id).innerHTML='<table><thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const arms=['base','exchange','predict','both'],titles=['只学行走','奖励换支','辅助预测足力','两者一起'];
function bar(n,d){return '<div class="bar"><i style="--v:'+n*100/d+'%"></i><b>'+n+'</b></div>'}
function walk(){let ns=[7811,7812,7813,7814,7815,7816];table('gait',['训练内容',...ns],arms.map((a,i)=>[titles[i],...ns.map(j=>{let r=D.gait.find(h=>h.panel===val('group')&&h.arm===a&&+h.seed===j);return r?bar(r[val('metric')],320):'待评'})]));by('coverage').textContent='已取得 '+D.gait.length+'/72 份正式成绩。列号代表不同训练随机种子。7811 至 7815 是原定五组，7816 为额外复现。同一组命令跨时序复用。'}
function pair(){
 const options=['base','early_fixed','early'],labels=['受限转移','提前固定','提前自适应'],f=val('dist')==='full';
 const sel=options.map(a=>D.pairs.find(r=>r.arm===a&&r.parent===val('id')&&r.card===val('card')&&(r.target||'full')===val('dist')));
 const cols=f?['peak_N','post_peak_N','peak20_Ns','slip_mm','J','progress_m']:['ms','post_peak_N','post20_Ns','path_above1N_mm','post_J','dist_m'];
 table('paired',['方法',f?'全段峰值 N':'到达 ms','放行后峰值 N','20 ms 冲量 N·s',f?'滑移 mm':'带载路径 mm','机械功 J','净程 m'],sel.map((r,i)=>[labels[i],...cols.map((k,j)=>(+r[k]).toFixed(j===0&&!f?0:[2,5].includes(j)?3:2))]));
 by('unit').textContent=f?'滑移和机械功含制动阶段。净程和最大 20 ms 单脚冲量从放行计。':'同距离均从放行时开始，带载路径按单脚垂向力大于 1 N 时的足端水平路程累加，和全段滑移口径不同。';
 const diff=i=>{let d=+sel[2][cols[i]]-sel[1][cols[i]];return (d>0?'+':'')+d.toFixed(i===2?3:2)};
 by('delta').textContent='提前自适应减去提前固定，放行后峰值相差 '+diff(1)+' N，20 ms 冲量相差 '+diff(2)+' N·s，机械功相差 '+diff(4)+' J。'}
function force(){const tags=['clean','lag6','gap12','mixed5'];table('timing',['方法','正常','晚 12 ms','突发丢包','五倍混合干扰'],['plain','age','blend','joint','plain'].map((m,i)=>[['原网络微调','加信号年龄','加解析融合','年龄 + 融合','解析方法'][i],...tags.map(t=>bar(D.force[m+(i===4?'pd9':val('rule'))+t].verified.toFixed(1),560))]))}
for(let id of ['id','card','dist'])by(id).onchange=pair;for(let id of ['group','metric'])by(id).onchange=walk;by('rule').onchange=force;pair();walk();force();
</script></html>'''
(out/'index.html').write_bytes(page.replace('DATASET',json.dumps(x,separators=(',',':'))).encode())
print(len(gait),'scored',len(native),'controls',len(prefix),'distance checks')
