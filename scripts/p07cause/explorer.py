"""Build an offline case navigator from the signed data tables, no external libraries."""
from pathlib import Path
import csv, json, statistics as st

OUT=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/cause'
def table(p):
    with (OUT/p).open(encoding='utf8') as f:return list(csv.DictReader(f))
def number(r,k,m=1):
    return round(float(r[k])*m,6) if r.get(k) else None
def index(p):return {r['id']:r for r in table(p)}

def build():
    windows={(r['id'],int(r['ms'])):r for r in table('fall/windows.csv')}
    timing=index('fall/first-signs.csv')
    hist=index('policy/history-thigh.csv')
    fw=[('f_pos',1000),('r_pos',1000),('com_z',1000),('fraction',100),('ftd_pos',1000),('f_target',1000),
        ('fu_thigh',1),('fq_thigh',1),('ftau_thigh',1),('ftau_knee',1),('pitch',1),('com_v',1),('fppo_knee',1)]
    rows=[]
    for r in table('fall/paired.csv'):
        key=r['id'];refs=r['pass_seeds'].split()
        keys=[key]+[i+'-'+key.split('-',1)[1]for i in refs]
        def pair(t):
            values=[[number(windows[(i,t)],k,m)for k,m in fw]for i in keys]
            def median(cols):
                ok=[x for x in cols if x is not None]
                return round(st.median(ok),6) if ok else None
            return [values[0],[median(col)for col in zip(*values[1:])]]
        rows.append(dict(id=key,kind='fall',ref=refs,t=list(range(0,2401,400)),
                         y=[pair(t)for t in range(0,2401,400)],
                         k=[int(timing[key][n])for n in ('arm20','tau2','pitch2','end_ms')]+[number(hist[key],'dx_mm_F')]))
    bw=[('root_mean_speed',1),('com_mean_speed',1),('com_signed_fwd',1),('com_abs_lat',1),('com_height_mm',1),
        ('abs_roll_deg',1),('knee_abs_norm_action',1),('abd_abs_norm_action',1),('knee_abs_tau_Nm',1),
        ('hip_abs_tau_Nm',1),('abd_abs_tau_Nm',1),('abs_load_y_mm',1),('abs_lat_Ns',1)]
    brakes=table('brake/windows.csv')
    matches={(r['id'],int(r['end_ms'])):r for r in brakes if int(r['end_ms'])-int(r['begin_ms'])==50}
    t=list(range(50,401,50))
    for r in table('brake/cases.csv'):
        key=r['id']
        rows.append(dict(id=key,kind='stop',ref=r['control_seeds'].split(),t=t,
                         y=[[[number(matches[(key,j)],pref+k,m)for k,m in bw]for pref in ('','ref_')] for j in t],
                         k=[number(r,n) for n in ('peak_ms','root_peak','com_window_max','rot_proj','leg_proj','first_bad_ms','com_proj')]))
    assert len(rows)==len({r['id']for r in rows})==588
    (OUT/'index.html').write_text(PAGE.replace('@@DATA@@',json.dumps(rows,allow_nan=False,separators=(',',':')))+'\n',encoding='utf8',newline='\n')

PAGE="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>P07 · 动作与支撑</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#19374b;background:#f3f6f9;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}header{background:#112e42;border-top:5px solid #34bcac;color:white}main,header>div{max-width:1160px;margin:auto;padding:18px}h1{font-size:25px;margin:4px 0}h2{font-size:18px;margin:0 0 8px}header small{letter-spacing:2px;color:#80dece}p{margin:6px 0}section{background:white;margin-bottom:12px;padding:16px;border:1px solid #d7e1ea;border-radius:12px}button,select,input{font:inherit;color:inherit;border:1px solid #ccd6de;border-radius:5px;background:white;padding:5px 9px;max-width:100%}button,select{cursor:pointer}button:hover,button:focus{background:#e7fcf9}#case{flex:1;min-width:175px}input{width:145px}input[type=range]{width:100%;accent-color:#007a76;padding:0}nav{display:flex;gap:7px;flex-wrap:wrap;align-items:center;margin:6px 0}a{color:#085f81}.pair{display:grid;grid-template-columns:1fr 1fr;gap:15px}.bad,.good{font-weight:700}.bad{color:#bc4c1a}.good{color:#007771}.dim{color:#526978;font-size:13px}.tip{border-left:3px solid #13877f;padding:8px 12px;background:#eef8f7;margin:8px 0}.tab{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}.tab td,.tab th{padding:7px 5px;text-align:right;border-bottom:1px solid #e1ebef}.tab td:first-child,.tab th:first-child{text-align:left}svg{display:block;width:100%;height:auto}.card{border:1px solid #dfebed;border-radius:8px;padding:10px}.card b{font-size:14px}#time{font-size:17px;font-weight:bold}.tools{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}.tab td{line-height:1.35}.tab tr:nth-child(odd){background:#fbfcfe}@media(max-width:820px){.pair{grid-template-columns:1fr}header>div,main{padding:10px}section{padding:11px}.tab{font-size:13px}.card{padding:6px}}
</style>
<header><div><small>MCP-RL　/　P07　/　GO2</small><h1>前足落点、整机质心与短停速度</h1><p>367 条后期跌倒　·　221 条短停失败　·　2,220 组同指令对照</p></div></header>
<main><section><nav><select id="kind"><option value="">全部类型</option><option value="fall">后期跌倒</option><option value="stop">短停失败</option></select><input id="find" placeholder="场景、种子、编号" aria-label="查找"><select id="case" aria-label="选择案例"></select><button id="prev">上一条</button><button id="next">下一条</button><span id="count"></span></nav>
<nav id="examples">代表例　</nav><div class="tools"><b id="name"></b><a id="film">查看这对原速回放 ↗</a></div>
<p class="dim" id="refs"></p><div class="tip" id="note"></div></section>
<section><div class="tools"><span id="time"></span><span><span class="bad">━━ 失败</span>　<span class="good">┅┅ 成功中位数</span></span></div><input id="step" type="range" min="0" step="1" aria-label="选择时间窗口"><div id="caption" class="dim"></div><div id="geometry"></div></section>
<div class="pair"><section><h2>同窗对照</h2><table class="tab" id="metrics"></table><p id="units" class="dim"></p></section><section><h2>窗口随时间的变化</h2><div id="plots"></div></section></div>
<section><h2>读图说明</h2><p>成功对照来自其他训练种子，初态、指令、场景、负载和偏置相同。每个指标先在各自窗口计算，再取成功组中位数。中位曲线不代表单一实际轨迹。</p><p>位置向前为正。前足力臂按同一时刻两前脚相对全机质心的位置和垂向力加权。落点按重新承重采样，目标足位置由关节目标计算。三者含义不同。短停按躯干速度的连续 101 点判定，窗口均值无法判定单点超速。没有观察值时显示横线。</p>
<p><a href="../review/index.html">查看高频速度与原事件</a>　<a href="README.md">完整力学分析</a>　<a href="fall/paired.csv">逐条跌倒对照</a>　<a href="brake/cases.csv">短停分解</a></p></section></main>
<script id="data" type="application/json">@@DATA@@</script>
<script>
const rows=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
let choices=rows, pos=0, row=null;
const movie={'7911-now-379':'01-fall-now-379','7914-straight-352':'02-fall-straight-352','7913-lag30-357':'03-fall-lag30-357','7911-now-94':'04-stop-now-94','7915-now-95':'05-stop-now-95'};
const bad='#bd4a16',good='#007771';
const labels={
fall:['前足力臂 mm','后足位置 mm','整机质心高度 mm','前足垂向冲量占比 %','前足承重落点 mm','目标前足 x（机体系）mm','前大腿目标 rad','前大腿实际 rad','前大腿力矩 N·m','前膝力矩 N·m','机身俯仰角 °','质心沿指令速度 m/s','前膝归一化动作'],
stop:['躯干水平速率 m/s','整机质心水平速率 m/s','质心前向速度 m/s','质心横速绝对值 m/s','质心高度 mm','横滚角绝对值 °','膝关节动作绝对值','髋外展动作绝对值','膝力矩绝对值 N·m','大腿力矩绝对值 N·m','髋外展力矩绝对值 N·m','垂向合力横向力臂绝对值 mm','净横向冲量绝对值 N·s']};
const fmt=(x,d=3)=>x==null?'—':Number(x).toFixed(d);
function filter(seed){
 choices=rows.filter(r=>(!$('kind').value||r.kind===$('kind').value)&&r.id.includes($('find').value.trim().toLowerCase()));
 $('case').innerHTML=choices.map((r,i)=>'<option value="'+i+'">'+r.id+' · '+(r.kind==='fall'?'后期跌倒':'短停失败')+'</option>').join('');
 if(!choices.length){$('count').textContent='没有匹配，仍显示上一条';return}
 choose(Math.max(0,choices.findIndex(r=>r.id===seed)));
}
function choose(i){
 if(!choices.length)return;pos=(i+choices.length)%choices.length;row=choices[pos];$('case').value=pos;
 $('count').textContent=(pos+1)+' / '+choices.length;
 $('step').max=row.t.length-1;$('step').value=row.kind==='fall'?5:3;
 $('name').textContent=row.id+' · '+({now:'立即转向',lag30:'延后 600 ms 转向',straight:'放行后直行'})[row.id.split('-')[1]];
 $('refs').textContent='同场景成功策略种子 '+row.ref.join('、')+'。下方时间轴只展示关键窗口，完整版信号在原事件页。';
 const k=row.k;
 $('note').textContent=row.kind==='fall'?'相对 0.8 秒基线，前足力臂持续缩短 20 mm 的确认时间为 '+k[0]+' ms，大腿有符号力矩下降 2 N·m 为 '+k[1]+' ms，俯仰增加 2° 为 '+k[2]+' ms，最终跌倒在 '+k[3]+' ms。仅替换两前大腿历史角后，前脚目标向前变化 '+fmt(k[4],2)+' mm。':'首次超线 '+k[5]+' ms，速度峰 '+k[0]+' ms。躯干峰速 '+fmt(k[1],5)+' m/s，整机质心窗口峰速 '+fmt(k[2],5)+' m/s。躯干峰速方向上的贡献依次为质心平移 '+fmt(k[6],5)+'、转动 '+fmt(k[3],5)+'、关节相对运动 '+fmt(k[4],5)+' m/s。';
 $('film').hidden=!movie[row.id];if(movie[row.id])$('film').href='../review/video/'+movie[row.id]+'.mp4';draw();
}
function bar(y){
 const X=x=>510+x*1.24;let html='<svg viewBox="0 0 940 160" role="img" aria-label="以质心为原点的前后足等效承重位置">';
 for(let x=-300;x<=300;x+=100)html+='<path d="M'+X(x)+' 29v108" stroke="'+(x===0?'#294256':'#dce6ec')+'"/><text x="'+X(x)+'" y="154" font-size="14" text-anchor="middle">'+x+'</text>';
 html+='<text x="510" y="20" text-anchor="middle" font-size="16">整机质心</text><text x="843" y="20" text-anchor="middle" font-size="15">前进方向 →</text>';
 for(let i=0;i<2;i++){
 let z=y[i],c=i?good:bad,h=53+56*i;
 html+='<text x="5" y="'+(h+5)+'" fill="'+c+'">'+(i?'成功':'失败')+'</text>';
 if(z[0]==null||z[1]==null)continue;
 html+='<line x1="'+X(z[1])+'" x2="'+X(z[0])+'" y1="'+h+'" y2="'+h+'" stroke="'+c+'" stroke-width="4"/>';
 for(let j=0;j<2;j++)html+='<circle cx="'+X(z[j])+'" cy="'+h+'" r="6" fill="'+c+'"/><text x="'+X(z[j])+'" y="'+(h-12)+'" text-anchor="middle" fill="'+c+'">'+(j?'后足 ':'前足 ')+fmt(z[j],1)+'</text>';
 }
 return html+'</svg>';
}
function graph(k,i){
 const points=row.y.flatMap(y=>[y[0][k],y[1][k]]).filter(x=>x!=null);
 let lo=Math.min(...points),hi=Math.max(...points);if(!(hi>lo))hi=lo+1;
 let x=j=>68+(row.t[j]-row.t[0])/(row.t.at(-1)-row.t[0])*391;
 const y=v=>81-(v-lo)/(hi-lo)*63;
 let h='<div class="card"><b>'+labels[row.kind][k]+'</b> <span class="bad">'+fmt(row.y[i][0][k])+'</span> / <span class="good">'+fmt(row.y[i][1][k])+'</span><svg viewBox="0 0 490 112">';
 h+='<path d="M68 18H459M68 81H459" stroke="#dce5eb"/><path d="M'+x(i)+' 8V89" stroke="#738593"/>';
 h+='<g fill="#587182" font-size="13"><text x="1" y="22">'+fmt(hi,2)+'</text><text x="1" y="85">'+fmt(lo,2)+'</text>';
 row.t.forEach((v,j)=>h+='<text x="'+x(j)+'" y="105" text-anchor="middle">'+v+'</text>');h+='</g>';
 for(let s=0;s<2;s++){
  let d='';let connected=false;row.y.forEach((r,j)=>{let v=r[s][k];if(v==null){connected=false;return}d+=(connected?'L':'M')+x(j)+' '+y(v);connected=true;});
  const c=s?good:bad;h+='<path d="'+d+'" stroke="'+c+'" stroke-width="2.5" fill="none" stroke-dasharray="'+(s?'6 3':'none')+'"/>';
  if(row.y[i][s][k]!=null)h+='<circle cx="'+x(i)+'" cy="'+y(row.y[i][s][k])+'" fill="'+c+'" r="4"/>';
 }
 return h+'</svg></div>';
}
function draw(){
 let i=+$('step').value,t=row.t[i],v=row.y[i],fall=row.kind==='fall';
 $('time').textContent=(fall?'放行':'停令')+'相对时间 '+(t-(fall?400:50))+' 至 '+t+' ms';
 $('caption').textContent=fall?'后足 ← 质心 → 前足，水平距离单位 mm。首窗在放行前。':'短停考核窗从停令后 200 ms 开始。越线时刻按 2 ms 原始采样确定。';
 $('geometry').innerHTML=fall?bar(v):'';
 $('metrics').innerHTML='<tr><th>信号</th><th>失败</th><th>对照</th><th>差</th></tr>'+labels[row.kind].map((k,j)=>{
 const a=v[0][j],b=v[1][j];return '<tr><td>'+k+'</td><td class="bad">'+fmt(a)+'</td><td class="good">'+fmt(b)+'</td><td>'+fmt(a==null||b==null?null:a-b)+'</td></tr>'}).join('');
 $('units').textContent=fall?'实际承重落点相对质心，关节目标几何相对机身。力矩按关节轴取符号，左右前腿取平均。':'关节量取四腿平均绝对值。净横向冲量由整机质心横向动量差得到。';
 $('plots').innerHTML=(fall?[0,3,8,10]:[0,1,3,12]).map(k=>graph(k,i)).join('');
}
for(let key in movie){let b=document.createElement('button');b.textContent=key;b.onclick=()=>{$('kind').value='';$('find').value='';filter(key)};$('examples').append(b)}
$('find').oninput=()=>filter();$('kind').onchange=()=>filter();$('case').onchange=()=>choose(+$('case').value);
$('step').oninput=draw;$('prev').onclick=()=>choose(pos-1);$('next').onclick=()=>choose(pos+1);filter('7911-now-379');
</script></html>"""

if __name__=='__main__':build()
