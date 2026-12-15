"""Generate the P07 offline dashboard from the signed local result tables. No network."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[2] / 'results/terrain_memory/p07'
FINAL = ROOT / 'final'


def rows(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dataset():
    arms = ['predict','holdonly','swaponly','events','band','holdband','swapband','coupled']
    fields = ['n','joint','any_fall','late','eligible_pre','stop_pass','stop_fail','motion']
    cells = {}
    for r in rows('cause/factor/arm_summary.csv'):
        if r['panel'] != 'all':
            continue
        key = '/'.join(r[k] for k in ['cohort','seed','condition'])
        c = cells.setdefault(key,{})
        a = r['arm']
        assert a not in c and a in arms
        c[a] = list(map(int,(r[k] for k in fields)))
        n,passed,fall,late,eligible,stop,fail,motion = c[a]
        assert 0 <= passed <= motion <= stop <= eligible <= n-fall
        assert stop+fail == eligible and 0 <= late <= fall
    for cohort,limit in [('main6',6),('matched3',3)]:
        for cond in ('all','short','combo','long','load','bias'):
            total = cells[f'{cohort}/all/{cond}']
            assert len(total)==(4 if limit==6 else 8)
            for arm,values in total.items():
                block = [cells[f'{cohort}/{s}/{cond}'][arm] for s in range(7911,7911+limit)]
                assert values == list(map(sum,zip(*block)))
                assert values[0] == limit*(960 if cond=='all' else 192)
                if limit==6:
                    assert all(cells[f'matched3/{s}/{cond}'][arm]==block[s-7911] for s in range(7911,7914))
    edges={}
    for r in rows('cause/factor/matched3_edges.csv'):
        if (r['arm_off'], r['arm_on'], r['endpoint']) != ('swapband','coupled','joint'):
            continue
        seed=r['seed'];cond=r['condition']
        ref = cells[f'matched3/{seed}/{cond}']
        n,plus,minus,both,neither = (int(r[k]) for k in ('registered','only_on','only_off','both','neither'))
        assert n == plus+minus+both+neither == ref['coupled'][0]
        assert plus+both == ref['coupled'][1] and minus+both == ref['swapband'][1]
        edges[f'{seed}/{cond}']=[n,plus,minus,both,neither]
    assert len(edges)==12
    markers = rows('final/marker_summary.csv')
    for group in ('late','joint'):
        m,=[r for r in markers if (r['seed'],r['arm'],r['condition'],r['group'])==('7913','coupled','compound',group)]
        assert int(m['n'])==int(m['eligible'])==cells['matched3/7913/combo']['coupled'][3 if group=='late' else 1]
        assert (int(m['both']),int(m['n']))==((173,175)if group=='late' else (12,12))
    g=[r for r in rows('final/decision/gate.csv') if r['cohort']=='all']
    assert len(g)==2 and all(int(r['greedy_wait'])==int(r['n'])==63 for r in g)
    q,=[r for r in rows('final/forecast/menu_summary.csv') if (r['model'],r['view'],r['subset'])==('joint','test_same','all')]
    assert int(q['groups'])==332 and int(q['parents'])==6 and round(float(q['gain_N']),4)==.0201
    assert cells['main6/all/all']['coupled'][1]==5103 and cells['matched3/all/all']['coupled'][1]==2469
    assert edges['7913/combo']==[192,8,95,4,85] and edges['7913/short']==[192,93,36,54,9]
    return dict(arms=arms,cells=cells,edges=edges)


HTML = r'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>P07 · 走停走实验结案</title>
<style>
:root{--ink:#112e3a;--sub:#516b75;--line:#d3e0e1;--pale:#eef4f4;--sea:#007669;--rust:#b54424;--sky:#255e9c}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f1f5f5;font:14px/1.6 system-ui,"Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main,.hdr{width:min(1200px,95%);margin:auto}header{background:#10323e;color:white;border-top:4px solid #43c6a6}
.hdr,.row,.group,.legend,.tabs,.choose,.stats,.values{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.hdr,.row{justify-content:space-between}
.hdr{padding:22px 0}.hdr p{color:#bed6dc}.title{font-size:12px;color:#88e1d1;letter-spacing:.13em;font-weight:650}
h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,3vw,30px);line-height:1.5}h2{font-size:19px;letter-spacing:.01em}h3{font-size:15px}
.digits{display:flex;gap:28px}.digits span{display:grid;color:#c0d6db;font-size:12px}.digits b{font-size:24px;color:white}
main{padding:14px 0 24px}.box{background:white;padding:17px 21px;border:1px solid var(--line);border-radius:12px;margin-bottom:13px;min-width:0}
.kicker{color:var(--sea);font-size:12px;font-weight:750;letter-spacing:.08em;margin-right:9px}
.note,small,.legend{color:var(--sub);font-size:12px}.note{font-size:13px;margin-top:8px}a{color:#006a66;text-underline-offset:3px}
button,select{cursor:pointer;border:1px solid #c6d7da;background:white;color:var(--ink);font:inherit;min-height:36px;padding:5px 12px;border-radius:7px;max-width:100%}
button[aria-pressed=true]{background:#164e59;color:white;border-color:#164e59}
button:hover:not([aria-pressed=true]){background:var(--pale)}:focus-visible{outline:3px solid #36a194;outline-offset:2px}
.tabs,.choose{gap:6px}.choose label{font-size:12px;color:var(--sub)}.choose select{font-size:14px;margin-left:5px}
.legend span:before{content:"";display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px;background:var(--sea)}
.legend .red:before{background:#cf5b35}.legend .grey:before{background:#d7e2e3}
#where{margin-top:12px}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;background:#dce8e9;margin:14px 0 11px;border:1px solid #dce8e9;border-radius:9px;overflow:hidden}
.stats>div{padding:11px 15px;background:#f7fafb;display:grid;gap:1px}
.stats b{font-size:clamp(21px,2.4vw,29px);line-height:1.4}.ok{color:var(--sea)}.loss{color:var(--rust)}
.yes{color:#d2f6ec}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;text-align:right;font-size:13px}
th,td{white-space:nowrap;padding:8px 9px;border-bottom:1px solid #e4ebec}th{font-size:12px;color:var(--sub);font-weight:600}td:first-child,th:first-child{text-align:left}
td strong{font:650 14px ui-monospace,Consolas,monospace}td:first-child{width:20%}td:first-child small{margin-left:10px}
tr:last-child td{border:0}tr.active{background:#eaf6f3}tbody tr:hover{background:#f4f7fb}
td.track{width:31%;min-width:140px}
.bar{height:15px;display:flex;overflow:hidden;background:#d7e2e3;border-radius:4px}
.bar i{display:block;height:100%;background:var(--sea)}.bar i:last-child{background:#cf5b35;margin-left:auto}
.explain{border-left:3px solid #bd7c25;background:#fff8ea;border-radius:0 5px 5px 0;color:#674919;margin-top:10px;padding:8px 11px;font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.tile{border-radius:9px;padding:13px;border:1px solid #dce6e7;background:#fafcfc}
.tile p{margin-top:5px}.tile h3{font-size:16px}
.values{justify-content:space-between;gap:4px;margin-bottom:8px}
.values b{font-size:21px;letter-spacing:-.02em}
.gains{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;padding-top:8px}.gains div{display:grid}
.gains b{font-size:19px}.swing{display:flex;height:13px;border-radius:3px;overflow:hidden}
.swing i{background:#abc6d1}.swing .won{background:#008475}.swing .lost{background:#cc5936}.swing .unchanged{background:#dce5e6}
.mini{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:12px}
.mini article{border-top:2px solid #8caaaf;padding:10px 3px 1px}
.mini b{font-size:22px;letter-spacing:-.025em}.mini p{font-size:13px;margin:5px 0}
footer{padding-bottom:10px}.links{display:flex;gap:15px;flex-wrap:wrap;margin-top:10px}
#bridge{margin:13px 0 10px}.tag{color:#006a5e;padding:3px 9px;background:#e4f4f0;font-weight:600;border-radius:5px}
@media(max-width:780px){
 .hdr{padding:14px 0}.digits{gap:22px}.digits b{font-size:19px}.box{padding:13px}.stats{grid-template-columns:1fr 1fr}.grid,.mini{grid-template-columns:1fr}
 .stats>div{padding:9px 10px}button,select{font-size:13px;padding:5px 8px}
 .tabs{display:grid;grid-template-columns:1fr 1fr;width:100%}.tabs button:last-child{grid-column:1/-1}
 .choose{justify-content:space-between;width:100%}.legend{gap:8px}h2{font-size:17px}
 .mini article{border-top-width:1px}.links{gap:10px}
 table,tbody{display:block}thead{display:none}tbody tr{display:grid;grid-template-columns:1fr 1fr;border-bottom:1px solid var(--line);gap:1px 8px;padding:8px 6px}
 td{padding:0;border:0;font-size:12px;text-align:left}td:first-child,td.track{grid-column:1/-1;width:100%}
 td.track{padding:5px 0}.bar{height:10px}td[data-k]:before{content:attr(data-k)" ";color:var(--sub);font-size:11px}
 .tile{padding:11px}.values b{font-size:18px}
}
@media(max-width:380px){.choose label{display:grid}.choose select{margin:0}.tabs button{padding:5px 3px;font-size:12px}}
@media print{.tabs,.choose,.group button{display:none}.hdr,.digits b,.digits span,.hdr p,.title{color:var(--ink)}header{background:white}body{background:white;print-color-adjust:exact}.tile,tr{break-inside:avoid}}
</style></head>
<body>
<header><div class="hdr">
<div><div class="title">MCP–RL　 /　 P07　 /　 2026.12.15</div><h1>四足机器人走停走实验结案</h1>
<p>Go2 刚地仿真　·　末权重统一评测　·　仅含停令位置</p></div>
<div class="digits"><span><b>36</b>末权重</span><span><b>108</b>评测面板</span><span><b>320</b>每面板停令位置</span></div>
</div></header>
<main>
<section class="box">
<div class="row"><h2><span class="kicker">01</span>同条件比较通过与跌倒</h2>
<div class="tabs" aria-label="快速定位">
<button id="main6">六种子 · 四臂</button><button id="matched3">三种子 · 八臂</button><button id="example">7913 · 复合反例</button></div></div>
<div class="row" id="where">
<div class="choose"><label>种子<select id="seed"></select></label><label>条件<select id="cond">
<option value="all">全部停令</option><option value="short">短停 0.4 s</option><option value="combo">复合扰动</option><option value="long">长停 2 s</option><option value="load">负载</option><option value="bias">髋偏置</option></select></label></div>
<strong id="scope" class="tag" aria-live="polite"></strong></div>
<p id="hint" class="note"></p>
<div class="stats" id="stats"></div>
<div class="row"><h3 id="comparison"></h3>
<div class="legend"><span>严格通过</span><span class="grey">其他未过</span><span class="red">全程跌倒</span></div></div>
<table><thead><tr><th>策略与附加项</th><th>占相同分母的比例</th><th>严格通过</th><th>通过率</th><th>跌倒</th><th>未稳 / 有资格</th></tr></thead><tbody id="results"></tbody></table>
<p class="note">严格通过要求跑满 12 秒、停前有向行进、放行前连续 0.2 秒停稳、速度与位移恢复，并在放行首秒完成指定的对角换支。各臂共享足力辅助预测。平滑指关节目标二阶差分惩罚。跌倒统计覆盖全程。</p>
<p class="explain" id="caption"></p>
</section>
<section class="box">
<div class="row"><h2><span class="kicker">02</span>已有换支奖励和平滑，再加停稳奖励会怎样？</h2>
<div class="group"><button id="invert">反向看移除奖励</button></div></div>
<div id="bridge" class="row"><div class="choose"><label>配对范围<select id="pairSeed"><option value="all">7911–7913 合计</option><option>7911</option><option>7912</option><option>7913</option></select></label></div><strong id="direction"></strong></div>
<div class="grid" id="cards"></div>
<p id="conclusion" class="explain"></p>
<p class="note">此区始终并列短停和复合扰动。只取八臂齐备的三个种子，固定同一训练种子、指令、评测时序和场景编号，比较分别训练的两份权重。新增与失去按逐位置的联合判定计算。姿态和接触历史可能分化，不能据此推定单步因果。</p>
</section>
<section class="box">
<h2><span class="kicker">03</span>独立证据与适用范围</h2><p class="note">以下为固定复核结果，采用各自的实验设计与分母，不随上方筛选变化。</p>
<div class="mini">
<article><h3>7913　·　复合扰动</h3><b>173 / 175</b><p>coupled 后期跌倒中，173 条在放行后两秒内达到两项诊断阈值。12 条严格通过的轨迹也全部达到。相对放行后 0.8 秒，前足相对质心的承重力臂缩短 ≥20 mm，前大腿有符号力矩下降 ≥2 N·m。</p><a href="marker_summary.csv">复核指标表</a></article>
<article><h3>P7X　·　等待决策</h3><b>126 / 126</b><p>63 个起点各有短、长两种停令。冻结学习门按部署规则全部选择等待。这些结果仍不能证明策略能区分何时值得等。</p><a href="decision/README.md">门控对照</a></article>
<article><h3>J6 离线候选　·　同观测</h3><b>+0.0201 N</b><p>角色与动作联合模型相对均匀选择的平均峰值改善。332 组候选仅来自 6 个起点，无法直接推断闭环收益。</p><a href="forecast/README.md">动作判别对照</a></article>
</div></section>
<footer>
<p class="note">离线页面已内嵌所有图表数据。下方明细与相邻报告链接需要保留仓库目录。不同面板复用同一训练权重，位置数不能当作独立训练次数。P08 尚属开发计划。</p>
<nav class="links"><a href="../cause/factor/README.md">配对分析</a><a href="../cause/factor/arm_summary.csv">全部计数</a><a href="../cause/factor/matched3_edges.csv">逐项转移</a><a href="../cause/index.html">力学复核</a><a href="../review/index.html">588 条时序</a><a href="../../../../docs/research/20261215-p08/THROUGHPUT.md">P08 计划</a></nav>
</footer></main>
<script type="application/json" id="data">@@DATA@@</script>
<script>
"use strict";
const $=id=>document.getElementById(id),D=JSON.parse($("data").textContent);
const labels=["足力辅助","停稳","换支","停稳＋换支","平滑","停稳＋平滑","换支＋平滑","三项联合"];
const number=n=>n.toLocaleString("zh-CN"),pct=(a,b)=>(a*100/b).toFixed(2)+"%",sign=x=>(x>0?"+":"")+x;
let cohort="main6",reverse=false;
function mode(m,s="all",c="all"){
 cohort=m;
 const six=m==="main6";
 $("seed").replaceChildren(new Option(six?"7911–7916 合计":"7911–7913 合计","all"));
 for(let i=7911;i<=(six?7916:7913);i++)$("seed").add(new Option(i,i));
 $("seed").value=s;$("cond").value=c;render();
}
function render(){
 const s=$("seed").value,c=$("cond").value,six=cohort==="main6",ex=!six&&s==="7913"&&c==="combo";
 for(const k of ["main6","matched3","example"])$(k).setAttribute("aria-pressed",String(k===(ex?"example":cohort)));
 const group=D.cells[cohort+"/"+s+"/"+c],arms=D.arms.filter(a=>a in group);
 const [n,j,f,l,e,p,u,m]=group.coupled;
 $("scope").textContent=arms.length+" 臂　·　每臂 "+number(n)+" 个位置";
 $("hint").textContent=(s==="all"?(six?"6 个种子":"3 个种子"):"单种子 "+s)+" × 3 种放行时序 × "+(c==="all"?"320":"64")+" 个停令位置。主批与拆分组共享部分记录，分母不可相加。";
 $("stats").innerHTML=[
  ["coupled · 严格通过",pct(j,n),number(j)+" / "+number(n),"ok"],
  ["coupled · 全程跌倒",number(f),pct(f,n)+" · 含后期 "+l+" 条","loss"],
  ["coupled · 停稳合格",e?pct(p,e):"—",e?number(p)+" / "+number(e)+" 条有资格":"无合格分母",""],
  ["coupled · 运动与停稳均过",number(m),number(m-j)+" 条仅欠指定换支",""]
 ].map(v=>'<div><small>'+v[0]+'</small><b class="'+v[3]+'">'+v[1]+'</b><small>'+v[2]+'</small></div>').join("");
 $("comparison").textContent="各训练组　·　"+$("cond").selectedOptions[0].text;
 $("results").replaceChildren();
 for(const a of arms){
  const [n,j,f,l,e,p,u,m]=group[a],tr=document.createElement("tr");
  if(a==="coupled")tr.className="active";
  tr.innerHTML='<td><strong>'+a+'</strong><small>'+labels[D.arms.indexOf(a)]+'</small></td>'+
    '<td class="track"><div class="bar"><i style="width:'+pct(j,n)+'"></i><i style="width:'+pct(f,n)+'"></i></div></td>'+
    '<td data-k="通过" class="ok">'+number(j)+'</td><td data-k="通过率">'+pct(j,n)+'</td>'+
    '<td data-k="跌倒" class="loss">'+number(f)+'</td><td data-k="未稳 / 资格">'+(e?number(u)+" / "+number(e):"— / 0")+'</td>';
  tr.title="全程跌倒 "+f+" 条，其中放行 1.5 秒后跌倒 "+l+" 条。停稳无资格 "+(n-e)+" 条。";
  $("results").append(tr);
 }

 const note=ex?"7913 在复合条件下，band 通过 192 条，coupled 通过 12 条。":"";
 $("caption").textContent=note+"停稳资格要求跑满全程且满足停前进度。提前终止与进度不足仍保留在严格通过率分母。资格为零时，“— / 0”表示无法评价停稳。";
 $("pairSeed").value=["7911","7912","7913"].includes(s)?s:"all";
 compare();
}
function compare(){
 const seed=$("pairSeed").value,from=reverse?"coupled":"swapband",to=reverse?"swapband":"coupled";
 $("direction").textContent=from+" → "+to;
 $("invert").textContent=reverse?"正向看增加奖励":"反向看移除奖励";
 $("cards").replaceChildren();
 const diff=[];
 for(const cond of ["short","combo"]){
  let [n,plus,minus,both,neither]=D.edges[seed+"/"+cond];
  if(reverse)[plus,minus]=[minus,plus];
  const key="matched3/"+seed+"/"+cond;
  const start=D.cells[key][from],end=D.cells[key][to];
  const net=plus-minus;diff.push(net);
  const card=document.createElement("article");card.className="tile";
  card.innerHTML='<div class="values"><h3>'+(cond==="short"?"短停 0.4 秒":"复合扰动")+'</h3>'+
   '<b class="'+(net>0?"ok":"loss")+'">'+sign(net)+' / '+n+'</b></div>'+
   '<div class="swing" aria-hidden="true">'+[["stable",both],["won",plus],["lost",minus],["unchanged",neither]].map(x=>'<i class="'+x[0]+'" style="width:'+pct(x[1],n)+'"></i>').join("")+'</div>'+
   '<div class="gains"><div>均通过<b>'+both+'</b></div><div class="ok">新增通过<b>+'+plus+'</b></div><div class="loss">失去通过<b>−'+minus+'</b></div></div>'+
   '<p>严格通过 <strong>'+start[1]+' → '+end[1]+'</strong>　·　全程跌倒 <strong>'+start[2]+' → '+end[2]+'</strong></p>'+
   '<small>两组均未通过 '+neither+' 条。净变化 '+sign(+(net*100/n).toFixed(2))+' 个百分点。</small>';
  $("cards").append(card);
 }
 const who=seed==="all"?"三个种子合计":"种子 "+seed;
 $("conclusion").textContent=who+"，"+(reverse?"移除":"增加")+"停稳奖励后，短停严格通过数净变化 "+sign(diff[0])+" 条，复合条件净变化 "+sign(diff[1])+" 条。"+
  (seed==="all"?"按种子拆开，7911 与 7912 的复合结果变化方向都与 7913 相反。":seed==="7913"?"同一种子的两个场景出现相反结果。":"切换到 7913 可核对相反方向的复合结果。");
}
$("main6").onclick=()=>mode("main6");$("matched3").onclick=()=>mode("matched3");
$("example").onclick=()=>mode("matched3","7913","combo");
$("seed").onchange=render;$("cond").onchange=render;
$("pairSeed").onchange=compare;$("invert").onclick=()=>{reverse=!reverse;compare()};
mode("main6");
</script></body></html>
'''


def main():
    payload = json.dumps(dataset(), ensure_ascii=False, separators=(',',':'), allow_nan=False)
    page=HTML.replace('@@DATA@@',payload.replace('<',r'\u003c'))
    path=FINAL/'index.html'
    path.write_text(page,encoding='utf-8',newline='\n')
    print(f'{path} · {path.stat().st_size:,} bytes')


if __name__=='__main__':
    main()
