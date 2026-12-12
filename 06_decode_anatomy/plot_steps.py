"""Draw one decode step of each engine from the traces that decode_anatomy.py recorded (run that first).

Writes decode_steps.local.html: (1) where a step's time goes, (2) one whole step, (3) one layer, zoomed in.

    python 06_decode_anatomy/plot_steps.py
"""

import json
from pathlib import Path

from decode_anatomy import ENGINES, LIMIT_MS, LOGS, ORDER, WARMUP, busy_and_idle, group_by_lesson, read_trace

OUT = Path(__file__).with_name("decode_steps.local.html")
LAYER = 10  # the layer shown in view 3
COLOR = {"MLP": "mlp", "lm_head": "head", "QKV": "qkvo", "o_proj": "qkvo"}  # everything else: "rest"


def collect(engine):
    """-> one engine's numbers for the three views"""
    step_ms = json.loads((LOGS / f"{engine}.json").read_text())[1][WARMUP:]
    steps, kernels = read_trace(LOGS / f"{engine}.sqlite")
    steps = steps[WARMUP:]
    kernels = [k for k in kernels if steps[0][0] <= k[1] <= steps[-1][1]]
    n, _, idle = busy_and_idle(steps, kernels, step_ms)
    pieces = group_by_lesson(engine, steps, kernels)
    busy = {"mlp": 0, "head": 0, "qkvo": 0, "rest": 0}
    for piece, (_, ms) in pieces.items():
        busy[COLOR.get(piece, "rest")] += ms

    before, layer, after = ORDER[engine]
    order = [piece for piece, count in before + 24 * layer + after for _ in range(count)]
    # A typical step: the one whose traced length is the median.
    by_length = sorted((s for s in steps if sum(s[0] <= k[1] <= s[1] for k in kernels) == len(order)),
                       key=lambda s: s[1] - s[0])
    s, e = by_length[len(by_length) // 2]
    in_step = [k for k in kernels if s <= k[1] <= e]
    marks = [[(a - s) / 1e3, (b - a) / 1e3, COLOR.get(piece, "rest"), piece]  # start us, length us, color, piece
             for piece, (_, a, b, _) in zip(order, in_step)]
    n_before, n_layer = (sum(count for _, count in part) for part in (before, layer))
    first = n_before + LAYER * n_layer
    return {"engine": engine, "kernels": round(n), "step": sum(step_ms) / len(step_ms), "busy": busy, "idle": idle,
            "traced": (e - s) / 1e6, "marks": marks, "layer": [first, first + n_layer], "perLayer": n_layer,
            "pieces": {p: [round(c), ms] for p, (c, ms) in pieces.items()}}


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>One decode step in three engines</title>
<style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--line:#e3e3e3;--idle:#ececec;
 --mlp:#257de0;--head:#f47230;--qkvo:#00b894;--rest:#555}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#333;--idle:#2c2c2c;
 --mlp:#338ced;--head:#e76624;--qkvo:#00a888;--rest:#b5b5b5}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:40px 0 2px}p{margin:2px 0 10px;color:var(--ink2);max-width:900px}
.key{display:flex;flex-wrap:wrap;gap:6px 20px;margin:16px 0 0}.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
svg{display:block;width:100%;height:auto}text{fill:var(--ink);font-size:14px}.ax{fill:var(--ink2);font-size:12px}.sub{fill:var(--ink2);font-size:12px}
table{border-collapse:collapse;margin-top:8px;font-variant-numeric:tabular-nums}td,th{padding:4px 14px 4px 0;text-align:right;border-bottom:1px solid var(--line)}td:first-child,th:first-child{text-align:left}
summary{cursor:pointer;margin-top:32px}
#tip{position:fixed;display:none;pointer-events:none;background:var(--ink);color:var(--bg);padding:5px 9px;border-radius:5px;font-size:13px;white-space:nowrap}
</style></head><body>
<h1>One decode step: one user, one token, three engines</h1>
<p>Qwen2.5-0.5B on an RTX 4060 Laptop. Colored or dark = a kernel is running. Light gray = the GPU is waiting. Hover over any block for details.</p>
<div class="key" id="key"></div>
<h2>1. Where the time goes</h2><p>Average step, measured without the profiler. The dashed line is the DRAM limit: reading all 988 MB of weights at 256 GB/s.</p><svg id="v1"></svg>
<h2>2. One whole step on the GPU</h2><p>Left to right: 24 layers, then lm_head. Recorded with nsys, which slows down launches, so the gaps look longer here than they really are. View 1 has the true lengths.</p><svg id="v2"></svg>
<h2>3. Zoom: only layer __LAYER__</h2><p>The same recording, one of the 24 layers, starting at its first kernel. Every block is one kernel.</p><svg id="v3"></svg>
<details><summary>All numbers (kernels and ms per step)</summary><div id="tab"></div></details><div id="tip"></div>
<script>
const D=__DATA__,LIMIT=__LIMIT__,NAME={mlp:"MLP",head:"lm_head",qkvo:"QKV and o_proj",rest:"everything else: attention, norms, RoPE, cache, sampling",idle:"GPU idle"};
const W=1140,L=150,R=70,NS="http://www.w3.org/2000/svg",tip=document.getElementById("tip");
const el=(p,t,a,s)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(s!=null)e.textContent=s;p.appendChild(e);return e};
const hover=(e,s)=>{e.onmousemove=v=>{tip.textContent=s;tip.style.display="block";tip.style.left=Math.min(v.clientX+12,innerWidth-tip.offsetWidth-8)+"px";tip.style.top=v.clientY+16+"px"};e.onmouseleave=()=>tip.style.display="none"};
const fill=c=>`fill:var(--${c})`;
document.getElementById("key").innerHTML=Object.keys(NAME).map(k=>`<span><i style="background:var(--${k})"></i>${NAME[k]}</span>`).join("");
function frame(id,max,ticks,unit,row){const s=document.getElementById(id),H=D.length*row+30;s.setAttribute("viewBox",`0 0 ${W} ${H}`);
 const x=v=>L+v/max*(W-L-R);for(const t of ticks){el(s,"line",{x1:x(t),x2:x(t),y1:0,y2:H-26,style:"stroke:var(--line)"});el(s,"text",{x:x(t),y:H-8,"text-anchor":"middle",class:"ax"},t+(t==ticks.at(-1)?" "+unit:""))}return[s,x,H]}
const lane=(s,d,y,sub)=>{el(s,"text",{x:0,y:y+17},d.engine);el(s,"text",{x:0,y:y+33,class:"sub"},sub)};
const range=(a,b)=>Array.from({length:Math.floor(a/b)+1},(_,i)=>i*b);
{const[s,x,H]=frame("v1",16,range(16,2),"ms",58);D.forEach((d,i)=>{const y=i*58+10;lane(s,d,y,Math.round(1000/d.step)+" tokens/s");let t=0;
 for(const[c,v]of[...Object.entries(d.busy),["idle",d.idle]]){const w=x(t+v)-x(t);const r=el(s,"rect",{x:x(t),y,width:Math.max(w-2,1),height:36,rx:3,style:fill(c)});hover(r,`${NAME[c]}: ${v.toFixed(2)} ms (${Math.round(v/d.step*100)}%)`);
  if(c=="idle"&&w>75)el(s,"text",{x:x(t)+8,y:y+23,"pointer-events":"none"},`idle ${Math.round(v/d.step*100)}%`);t+=v}
 el(s,"text",{x:x(t)+8,y:y+23},d.step.toFixed(1)+" ms")});
 el(s,"line",{x1:x(LIMIT),x2:x(LIMIT),y1:0,y2:H-26,style:"stroke:var(--ink);stroke-dasharray:5 4;stroke-width:1.5"});}
{const max=Math.ceil(Math.max(...D.map(d=>d.traced))/2)*2,[s,x]=frame("v2",max,range(max,2),"ms",66);D.forEach((d,i)=>{const y=i*66+10;lane(s,d,y,d.kernels+" kernels");
 const g=el(s,"rect",{x:x(0),y,width:x(d.traced)-x(0),height:42,style:fill("idle")});hover(g,"GPU idle");
 for(const[a,b,c,p]of d.marks){const r=el(s,"rect",{x:x(a/1e3),y,width:x(b/1e3)-x(0),height:42,style:fill(c)});hover(r,`${p}: ${b.toFixed(1)} µs`)}})}
{const end=d=>{const m=d.marks[d.layer[1]-1];return m[0]+m[1]-d.marks[d.layer[0]][0]},max=Math.ceil(Math.max(...D.map(end))/100)*100,[s,x]=frame("v3",max,range(max,100),"µs",84);
 D.forEach((d,i)=>{const y=i*84+24,m=d.marks.slice(...d.layer),t0=m[0][0];lane(s,d,y,d.perLayer+" kernels");const g=el(s,"rect",{x:x(0),y,width:x(end(d))-x(0),height:42,style:fill("idle")});hover(g,"GPU idle: waiting for the next launch");
 const G=[];for(const[a,b,c,p]of m){const X=x(a-t0),w=x(b)-x(0),r=el(s,"rect",{x:X,y,width:w,height:42,style:fill(c)});hover(r,`${p}: ${b.toFixed(1)} µs`);
  if(G.length&&G.at(-1).p==p)G.at(-1).t+=b;else G.push({p,X,t:b})}
 const used=[];for(const q of G.sort((a,b)=>b.t-a.t)){const e=el(s,"text",{x:q.X,y:y-6,class:"sub"},q.p.replace(" + add","")),z=q.X+e.getComputedTextLength()+6; // longest pieces get their label first
  if(used.some(([a,b])=>q.X<b&&z>a))e.remove();else used.push([q.X,z])}})}
{const P=[...new Set(D.flatMap(d=>Object.keys(d.pieces)))];document.getElementById("tab").innerHTML="<table><tr><th>piece</th>"+D.map(d=>`<th colspan=2>${d.engine}</th>`).join("")+"</tr>"+P.map(p=>`<tr><td>${p}</td>`+D.map(d=>d.pieces[p]?`<td>${d.pieces[p][0]}</td><td>${d.pieces[p][1].toFixed(2)} ms</td>`:"<td></td><td></td>").join("")+"</tr>").join("")+`<tr><td>GPU idle</td>${D.map(d=>`<td></td><td>${d.idle.toFixed(2)} ms</td>`).join("")}</tr></table>`}
</script></body></html>"""

if __name__ == "__main__":
    data = [collect(engine) for engine in ENGINES]
    OUT.write_text(PAGE.replace("__DATA__", json.dumps(data)).replace("__LIMIT__", str(LIMIT_MS))
                   .replace("__LAYER__", str(LAYER)))
    print(f"wrote {OUT}")
