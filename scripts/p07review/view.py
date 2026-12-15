"""Build a self-contained, offline P07 trace comparison page with no external dependencies."""
import argparse
import json
import math
from pathlib import Path


def finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def build(records):
    if not records:
        raise ValueError('No records')
    seen = set()
    for item in records:
        key = item['id']
        if key in seen:
            raise ValueError(f'Duplicate ID {key}')
        seen.add(key)
        t = item['t']
        if not t or any(not math.isfinite(v) for v in t) or any(b < a for a,b in zip(t,t[1:])):
            raise ValueError(f'Invalid time grid for {key}')
        if not item['series']:
            raise ValueError(f'Missing signals for {key}')
        for x in item['series']:
            x['limit'] = finite(x.get('limit'))
            for side in ('bad', 'good'):
                if len(x[side]) != len(t):
                    raise ValueError(f'Signal length mismatch for {key} / {x["title"]}')
                x[side] = [finite(n) for n in x[side]]
    raw = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    # Keep even untrusted labels inside the non-executable data element.
    return PAGE.replace('@@TRACE_ROWS@@', raw.replace('<', r'\u003c').replace('&', r'\u0026'))


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>P07 · 四足机器人停走与换支复核</title>
<style>
:root{--ink:#102c3d;--muted:#52697a;--line:#d5e0e4;--paper:#fff;--blue:#006d73;--red:#bd421c;--gold:#866115;--pale:#e4f4f1}
*{box-sizing:border-box}
body{margin:0;background:#eef3f5;color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main,header>div{width:min(1440px,96%);margin:auto}
header{background:#102e40;color:white;border-top:4px solid #4ecab9}
header>div,.flex,.actions,.legend,.filters,.readout,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header>div{justify-content:space-between;padding:18px 0}
h1,h2,h3,p{margin:0}h1{font-size:clamp(20px,2vw,27px);line-height:1.4;letter-spacing:.02em}
h2{font-size:19px}h3{font-size:15px}.tag{font:600 11px/1.65 ui-monospace,monospace;letter-spacing:.15em;color:#8ddace}
.metrics{display:flex;gap:24px}.metrics>span{display:grid;color:#bfd6e1;font-size:12px}.metrics b{font-size:23px;color:white;line-height:1.3}
small,.sub,.muted{font-size:12px;color:var(--muted)}.sub{margin-top:3px;font-size:13px}
main{padding:14px 0 28px}.box,article{background:var(--paper);border:1px solid var(--line);border-radius:10px;min-width:0}
.box{padding:13px 16px;margin-bottom:12px}
button,input,select{font:inherit;color:inherit;max-width:100%;min-width:0}
button,select,input[type=search]{border:1px solid #c2d1d8;border-radius:6px;background:white;padding:6px 10px;min-height:36px}
button,select,input[type=range]{cursor:pointer}
button:hover:not(:disabled),button[aria-current=true]{color:#005c64;border-color:#35928b;background:var(--pale)}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:3px solid #23938d;outline-offset:2px}
a{color:#00636c;text-underline-offset:3px}
.filters{gap:9px;display:grid;grid-template-columns:minmax(180px,2fr) repeat(3,minmax(105px,1fr)) auto}
.filters label{display:grid;gap:3px;color:var(--muted);font-size:12px}
.filters input,.filters select{width:100%;font-size:14px;color:var(--ink)}
.filters button{align-self:end}
.actions{margin-top:10px;gap:8px}.actions select{flex:1;min-width:160px}
#count{color:var(--blue);font-weight:700;min-width:86px;text-align:center}
.quick{margin-top:11px;border-top:1px solid #e3eaee;padding-top:10px;gap:6px}
.quick button{min-height:32px;font-size:12px;padding:4px 9px}.quick span{margin-right:4px}
.row{justify-content:space-between}.id{font-family:ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
.badge{border-radius:5px;font-size:13px;font-weight:650;background:#fff0e9;color:#a83c18;padding:4px 9px}
#info{overflow-wrap:anywhere}
.events{display:flex;gap:7px;margin-top:12px;flex-wrap:wrap}
.events button{text-align:left;flex:1 1 155px;padding:8px 10px;background:#f6f9fa;border-color:#dde6ea;font-size:13px;min-width:0;overflow-wrap:anywhere}
.events span{display:flex;justify-content:space-between;gap:6px;align-items:baseline;flex-wrap:wrap}
.events b{color:var(--blue);white-space:nowrap}.events small{display:block;margin-top:3px;line-height:1.45}
.legend{gap:16px;font-size:12px;color:var(--muted)}
.key:before{content:"";display:inline-block;width:19px;vertical-align:middle;margin-right:6px;border-top:3px solid var(--red)}
.key.b:before{border-top-color:var(--blue);border-top-style:dashed}.key.c:before{border-top:2px dotted var(--gold)}
#sync{position:sticky;top:0;z-index:3;box-shadow:0 3px 8px #1637460a;padding:9px 14px}
.readout{margin-top:5px;gap:8px}.readout button{min-height:30px;padding:1px 10px}
#scrub{flex:1;accent-color:var(--blue);height:24px;margin:0}
#time{font-size:16px;font-weight:750;color:var(--blue);min-width:90px;text-align:right}
#charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:11px}
article{padding:12px 14px 8px}
.plot{height:clamp(184px,22vh,255px);margin-top:2px}
svg{width:100%;height:100%;display:block;touch-action:pan-y;cursor:crosshair}
svg text{font:11px ui-monospace,Consolas,monospace;fill:var(--muted)}
.vals{display:flex;gap:13px;flex-wrap:wrap;font-size:12px;margin-top:4px}.vals strong{font-size:15px}
.bad{color:var(--red)}.good{color:var(--blue)}.lim{color:var(--gold);font-size:12px}
footer{margin-top:14px;font-size:13px;color:var(--muted)}
footer p{margin-top:4px}.warn{border-left:3px solid #cc8b2c;padding-left:10px;color:#684912}
[hidden]{display:none!important}
@media(max-width:780px){
main,header>div{width:94%}header>div{gap:11px;padding:12px 0}.metrics{gap:20px}.metrics b{font-size:19px}
.filters{grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}.filters label:first-child{grid-column:1/3}.filters button{grid-column:3;grid-row:1}
.filters input,.filters select{font-size:13px;padding:6px 4px}
.actions select{flex-basis:100%;order:-1}.actions{justify-content:space-between}.actions button{flex:1}
.box,article{padding:11px}#charts{grid-template-columns:1fr}.plot{height:182px}
#sync{padding:8px 10px}.legend{gap:10px;font-size:11px}.events button{flex-basis:135px}.row,.flex{gap:7px}
#time{font-size:14px;min-width:72px}.readout{gap:6px}.wide{display:none}.vals{gap:9px}
}
@media print{header{background:white;color:var(--ink)}.metrics,.tag,#navigation,#scrub,.readout button{display:none}#sync{position:static}.plot{height:150px}article{break-inside:avoid}}
</style></head>
<body>
<header><div><div><div class="tag">MCP-RL &nbsp; / &nbsp; P07 &nbsp; · &nbsp; GO2</div><h1>停走与换支　失败轨迹复核</h1></div>
<div class="metrics"><span><b id="total"></b>轨迹总数</span><span><b id="nf"></b>后期跌倒</span><span><b id="ns"></b>停稳失败</span><span><b id="paired"></b>有同指令对照</span></div></div></header>
<main>
<section class="box" id="navigation">
<div class="filters">
<label>查找轨迹<input type="search" id="query" placeholder="编号、种子、指令组、场景号" autocomplete="off"></label>
<label>训练种子<select id="seed"><option value="">全部种子</option></select></label>
<label>放行方式<select id="panel"><option value="">全部时序</option><option value="now">立即转向</option><option value="lag30">延迟 600 ms</option><option value="straight">直行</option></select></label>
<label>失败类别<select id="kind"><option value="">全部类别</option><option value="fall">后期跌倒</option><option value="stop">停稳失败</option></select></label>
<button id="clear">清除筛选</button>
</div>
<div class="actions">
<select id="pick" aria-label="定位轨迹"></select>
<button id="prev">← 上一条</button><span id="count" aria-live="polite"></span><button id="next">下一条 →</button>
</div>
<div class="flex quick" id="quick"><span class="muted">代表案例</span></div>
</section>
<section id="empty" hidden class="box">没有匹配的轨迹。请更改筛选条件，或点击代表案例。</section>
<div id="focus">
<section class="box">
<div class="row"><div class="flex"><span class="badge" id="failure"></span><h2 class="id" id="title"></h2><span id="panelName"></span></div>
<a id="movie" hidden target="_blank" rel="noopener">查看同目录配套视频 ↗</a></div>
<p class="sub" id="info"></p>
<div id="events" class="events"></div>
</section>
<section id="sync" class="box">
<div class="row"><strong id="origin"></strong>
<div class="legend"><span class="key">失败轨迹</span><span class="key b">成功中位数</span><span class="key c">判据或参考线</span></div></div>
<div class="readout"><button id="back" aria-label="前一个采样点">−</button><input id="scrub" aria-label="同步采样时间" type="range" min="0" max="1" step="1">
<button id="forward" aria-label="后一个采样点">+</button><output id="time" for="scrub"></output></div>
<small id="hint">移动指针、拖动时间轴或点击事件可同步查看四图。时间轴聚焦后可按左右方向键逐点查看。</small>
</section>
<section id="charts" aria-label="同步轨迹对照"></section>
</div>
<footer>
<p class="warn"><strong>如何解释差异</strong>　对照曲线取同指令成功轨迹在各采样时刻的中位数。它可能不对应某一条真实轨迹。即使命令一致，各训练种子的姿态、步态相位和接触历史仍可能不同。偏差出现的先后顺序只能提示排查方向，不能据此认定因果。</p>
<p>本页只覆盖后期跌倒和停稳失败两类。每个面板沿用原相对时间，事件定位取最近可见采样点，缺测位置留空。参考线只帮助读数，正式判定以原始全频日志和连续窗口为准。差值按失败轨迹减成功中位数计算。</p>
<p>页面数据与图形均可离线使用。视频单独存放在相邻的 <code>video/</code> 文件夹中。未提供视频时仍可浏览所有曲线。</p>
</footer>
</main>
<script id="payload" type="application/json">@@TRACE_ROWS@@</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const records=JSON.parse($("payload").textContent);
const kinds={fall:"后期跌倒",stop:"停稳失败"},panels={now:"立即转向",lag30:"延迟 600 ms 转向",straight:"直行"};
const examples=[
 ["7911-now-379","01-fall-now-379.mp4"],["7914-straight-352","02-fall-straight-352.mp4"],
 ["7913-lag30-357","03-fall-lag30-357.mp4"],["7911-now-94","04-stop-now-94.mp4"],["7915-now-95","05-stop-now-95.mp4"]
];
const el=(tag,txt,cls)=>{let n=document.createElement(tag);if(txt!=null)n.textContent=txt;if(cls)n.className=cls;return n};
const text=(id,t)=>{$(id).textContent=t};
const meta=r=>[r.id,r.seed,r.panel,r.world,r.group,r.kind,kinds[r.kind],panels[r.panel]].join(" ").toLowerCase();
const index=records.map(meta),ids=new Map(records.map((r,i)=>[r.id,i]));
const ok=Number.isFinite;
const fmt=v=>!ok(v)?"—":v===0?"0":Number(v.toPrecision(4)).toString();
const rate=k=>records.filter(r=>r.kind===k).length;
text("total",records.length);text("ns",rate("stop"));text("nf",rate("fall"));text("paired",records.filter(r=>r.controls.length).length);
for(let seed of [...new Set(records.map(r=>r.seed))].sort((x,y)=>x-y))$("seed").add(new Option(seed,seed));
let hits=[],pos=0,r,charts=[],cursor=0,frame=0;
function clearFilters(){for(let id of ["query","seed","panel","kind"])$(id).value=""}
function filter(target=r?.id){
 const words=$("query").value.trim().toLowerCase().split(/\s+/);
 hits=records.map((_,i)=>i).filter(i=>{
  const v=records[i];
  return ["seed","panel","kind"].every(k=>!$(k).value||$(k).value===String(v[k])) &&
   words.every(s=>/^\d+$/.test(s)?[v.seed,v.world].some(z=>Number(s)===Number(z)):index[i].includes(s));
 });
 $("pick").replaceChildren(...hits.map((i,j)=>{let v=records[i];return new Option(v.id+" · "+kinds[v.kind]+" · "+panels[v.panel]+" · "+v.group,j)}));
 choose(Math.max(0,hits.indexOf(ids.get(target))));
}
function choose(j){
 pos=Math.min(Math.max(0,j),Math.max(0,hits.length-1));
 r=records[hits[pos]];
 $("empty").hidden=!!r;$("focus").hidden=!r;$("pick").disabled=!r;
 $("prev").disabled=pos===0;$("next").disabled=pos>=hits.length-1;
 text("count",(r?pos+1:0)+" / "+hits.length);
 for(const b of $("quick").querySelectorAll("button"))b.setAttribute("aria-current",String(b.dataset.id===r?.id));
 if(!r){charts=[];return}
 $("pick").value=String(pos);
 text("title",r.id);text("failure",kinds[r.kind]);text("panelName",panels[r.panel]);
 text("info","场景 "+r.world+"　·　指令组 "+r.group+"　·　对照种子 "+(r.controls.join("、")||"无可用对照")+"　·　"+r.t.length+" 个显示采样点");
 const ex=examples.find(x=>x[0]===r.id);
 $("movie").hidden=!ex;if(ex)$("movie").href="video/"+ex[1];
 text("origin",r.kind==="fall"?"放行后时间（ms）":"停令下发后时间（ms）");
 $("events").replaceChildren();
 for(let [label,ms,note] of r.events){
  let b=el("button"),head=el("span");
  head.append(el("strong",label),el("b",ok(ms)?fmt(ms)+" ms":"未观测到"));
  b.append(head,el("small",note));b.disabled=!ok(ms);
  b.onclick=()=>seek(nearest(ms));$("events").append(b);
 }
 cursor=0;$("scrub").max=r.t.length-1;
 $("charts").replaceChildren();
 charts=r.series.map(s=>{
  const node=el("article"),h=el("div",null,"row"),v=el("div",null,"vals"),canvas=el("div",null,"plot");
  const u=s.unit?"（"+s.unit+"）":"";
  h.append(el("h3",s.title+u),el("span",ok(s.limit)?"参考线 "+fmt(s.limit)+" "+s.unit:"","lim"));
  const values=["失败","中位","差值"].map((name,k)=>{let d=el("span",name+" ",["bad","good","muted"][k]),i=el("strong");d.append(i);v.append(d);return i});
  node.append(h,v,canvas);$("charts").append(node);
  return {s,canvas,values};
 });
 plot();
}
function nearest(t){
 let a=0,b=r.t.length-1;
 while(a<b){let m=(a+b)>>1;if(r.t[m]<t)a=m+1;else b=m}
 return a>0&&Math.abs(r.t[a-1]-t)<Math.abs(r.t[a]-t)?a-1:a;
}
const ns="http://www.w3.org/2000/svg";
function svg(parent,tag,attrs,label){
 const node=document.createElementNS(ns,tag);
 for(const [k,v]of Object.entries(attrs))node.setAttribute(k,v);
 if(label!=null)node.textContent=label;
 parent.appendChild(node);return node;
}
function plot(){
 if(!r)return;
 let low=Math.min(0,r.t[0]),high=Math.max(1,r.t[r.t.length-1]);
 for(const d of charts){
  const {canvas,s}=d;
  canvas.replaceChildren();
  let W=Math.max(205,canvas.clientWidth),H=canvas.clientHeight||190;
  const a=svg(canvas,"svg",{viewBox:"0 0 "+W+" "+H,role:"img","aria-label":s.title+"，失败轨迹与成功中位数"});
  const z=[...s.bad,...s.good,s.limit].filter(ok);
  let min=z.length?Math.min(...z):0,max=z.length?Math.max(...z):1;
  const pad=(max-min||Math.max(0.01,Math.abs(max)*.25))*.09;
  min-=pad;max+=pad;
  const raw=(max-min)/4,mag=10**Math.floor(Math.log10(raw));
  const step=([1,2,2.5,5,10].find(n=>n*mag>=raw)||10)*mag;
  const yt=[];
  for(let j=Math.ceil(min/step);j<=Math.floor(max/step)&&yt.length<8;j++)yt.push(j*step);
  let L=Math.max(38,...yt.map(v=>fmt(v).length*7+10)),R=W-18,T=12,B=H-26;
  const x=t=>L+(t-low)/(high-low)*(R-L),y=v=>B-(v-min)/(max-min)*(B-T);
  d.x=x;d.y=y;
  const line=(x1,y1,x2,y2,stroke,more={})=>svg(a,"line",{x1,y1,x2,y2,stroke,...more});
  const label=(x,y,t,anchor)=>svg(a,"text",{x,y,"text-anchor":anchor},t);
  for(const v of yt){
   line(L,y(v),R,y(v),v===0?"#b7c8cf":"#e4ebee");label(L-7,y(v)+4,fmt(v),"end");
  }
  const n=W<360?3:W<550?4:6;
  for(let j=0;j<=n;j++){
   const v=low+(high-low)*j/n;
   line(x(v),T,x(v),B,"#e5ecef");
   label(x(v),B+17,String(Math.round(v)),j===n?"end":j===0?"start":"middle");
  }
  line(L,B,R,B,"#b9cbd2");
  if(ok(s.limit))line(L,y(s.limit),R,y(s.limit),"#866115",{"stroke-dasharray":"2 3","stroke-width":1.5});
  for(const [field,color]of [["good","#006d73"],["bad","#bd421c"]]){
   let path="",move=true;
   s[field].forEach((v,i)=>{
    if(!ok(v)){move=true;return}
    path+=(move?"M":"L")+x(r.t[i]).toFixed(2)+" "+y(v).toFixed(2)+" ";move=false;
   });
   svg(a,"path",{d:path,fill:"none",stroke:color,"stroke-linejoin":"round","stroke-width":2,"stroke-dasharray":field==="good"?"6 3":"none"});
  }
  d.bar=line(L,T,L,B,"#314b60",{"stroke-dasharray":"3 2"});
  d.dots=["#bd421c","#006d73"].map(fill=>svg(a,"circle",{r:4,fill,stroke:"white","stroke-width":1.4}));
  function point(evt){
   const rect=a.getBoundingClientRect();
   seek(nearest(low+((evt.clientX-rect.left)*W/rect.width-L)*(high-low)/(R-L)));
  }
  a.addEventListener("pointermove",evt=>{if(evt.pointerType!=="touch"||evt.buttons)point(evt)});
  a.addEventListener("pointerdown",point);
 }
 seek(cursor);
}
function seek(i){
 if(!r)return;
 cursor=Math.max(0,Math.min(r.t.length-1,i));
 const t=r.t[cursor];text("time",t+" ms");$("scrub").value=cursor;
 $("scrub").setAttribute("aria-valuetext",t+" 毫秒");
 $("back").disabled=cursor===0;$("forward").disabled=cursor===r.t.length-1;
 for(let d of charts){
  let x=d.x(t),v=d.s.bad[cursor],w=d.s.good[cursor];
  d.bar.setAttribute("x1",x);d.bar.setAttribute("x2",x);
  [v,w].forEach((n,k)=>{
   let dot=d.dots[k];dot.style.display=ok(n)?"":"none";
   if(ok(n)){dot.setAttribute("cx",x);dot.setAttribute("cy",d.y(n))}
   d.values[k].textContent=fmt(n);
  });
  d.values[2].textContent=ok(v)&&ok(w)?(v>w?"+":"")+fmt(v-w):"—";
 }
}
for(const [id,filename] of examples){
 const i=ids.get(id);if(i==null)continue;
 const v=records[i],b=el("button",filename.slice(0,2)+"  "+(v.kind==="fall"?"跌倒":"停稳")+" · "+panels[v.panel]+" · "+v.world);
 b.dataset.id=id;b.title=id;b.onclick=()=>{clearFilters();filter(id)};
 $("quick").append(b);
}
$("pick").onchange=()=>choose(+$("pick").value);
$("query").oninput=()=>filter();
for(const k of ["seed","kind","panel"])$(k).onchange=()=>filter();
$("clear").onclick=()=>{clearFilters();filter()};
$("prev").onclick=()=>choose(pos-1);$("next").onclick=()=>choose(pos+1);
$("back").onclick=()=>seek(cursor-1);$("forward").onclick=()=>seek(cursor+1);
$("scrub").oninput=()=>seek(+$("scrub").value);
window.addEventListener("resize",()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(plot)});
window.addEventListener("beforeprint",plot);window.addEventListener("afterprint",plot);
filter(examples[0][0]);
</script></body></html>
'''


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.input.resolve() == args.output.resolve():
        cli.error('Input and output must differ')
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    page = build(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding='utf-8', newline='\n')
    print(f'{args.output}: {len(data)} records, {args.output.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
