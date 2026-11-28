"""Umuhanda Risk Intelligence: decision dashboard for the SYNTHETIC Rwanda road-crash project (one HTML file, Plotly embedded)."""
import json
from pathlib import Path
import pandas as pd
from plotly.offline import get_plotlyjs


def _sim_json(sim, cats):
    pre, clf = sim.named_steps["pre"], sim.named_steps["clf"]
    ohe, age = pre.named_transformers_["cat"], pre.named_transformers_["age"]
    coef, i, out = clf.coef_[0], 0, {"b": float(clf.intercept_[0]), "cat": {}, "opts": {}}
    for c, lv in zip(cats, ohe.categories_):
        out["cat"][c] = {str(l): float(coef[i + k]) for k, l in enumerate(lv)}; out["opts"][c] = [str(l) for l in lv]; i += len(lv)
    out["age"] = {"med": float(age.named_steps["imp"].statistics_[0]), "mean": float(age.named_steps["sc"].mean_[0]),
                  "sc": float(age.named_steps["sc"].scale_[0]), "w": float(coef[i])}
    return out


def build_dashboard(df, payload, path, tables_dir=None):
    out = Path(tables_dir) if tables_dir else Path(path).parent
    ov = float(df["grievous_or_fatal"].mean() * 100)
    def r(mask): s = df.loc[mask, "grievous_or_fatal"]; return f"{s.mean()*100:.0f}", str(len(s))
    mo = df["vehicle_primary"] == "Motorcycle"
    st = {"PED": r(df.other_party == "Pedestrian"), "CAR": r(df.other_party == "Car"), "NOH": r(mo & (df.helmet_worn == "No")),
          "HEL": r(mo & (df.helmet_worn == "Yes")), "LATE": r(df.hour >= 20), "MID": r((df.hour >= 10) & (df.hour <= 15)),
          "KGL": r(df.province == "Kigali City"), "OTH": r(df.province != "Kigali City")}
    sim = _sim_json(payload["sim"], payload["sim_cats"])
    cols = ["g", "y", "p", "di", "rd", "h", "w", "mo", "li", "op", "vp", "ro", "wx", "rc", "sl", "hb", "hm", "al", "sp", "ag", "sv", "k", "la", "lo"]
    src = [df.grievous_or_fatal, df.year, df.province, df.district, df.street_or_road, df.hour, df.crash_datetime.dt.dayofweek, df.month,
           df.lighting, df.other_party, df.vehicle_primary, df.road_class, df.weather, df.road_condition, df.speed_limit_kmh.astype(str),
           df.hour_band, df.helmet_worn, df.alcohol_suspected, df.speeding_suspected, df.driver_age.round(0), df.severity, df.persons_killed,
           df.latitude.round(4), df.longitude.round(4)]
    rows = []
    for t in zip(*src):
        d = {}
        for c, v in zip(cols, t):
            v = v.item() if hasattr(v, "item") else v
            d[c] = None if (isinstance(v, float) and v != v) else v
        rows.append(d)
    def rd(name):
        f = out / name
        return pd.read_csv(f) if f.exists() else None
    boot, plant, clog = rd("bootstrap_ci.csv"), rd("planted_vs_estimated.csv"), rd("cleaning_log.csv")
    rho = float(plant["planted"].corr(plant["estimated"], method="spearman")) if plant is not None else float("nan")
    D = {"rows": rows, "ov": ov, "res": payload["results"], "imp": payload["importance"], "sim": sim, "ts": payload["test_scores"],
         "boot": [] if boot is None else boot.to_dict("records"), "clog": [] if clog is None else clog[["step", "issue", "rows_affected"]].to_dict("records")}
    h = TEMPLATE.replace("%%PLOTLY%%", get_plotlyjs()).replace("%%DATA%%", json.dumps(D).replace("</", "<\\/"))
    ra = payload["results"]["A"]; ba = [x for x in ra["test"] if x["model"] == ra["best"]][0]
    rb = payload["results"]["B"]; bb = [x for x in rb["test"] if x["model"] == rb["best"]][0]
    for k, v in {"N": f"{len(df):,}", "OV": f"{ov:.1f}", "RAW": f"{payload['raw_rows']:,}", "TESTN": str(payload["split"]["test"]),
                 "RHO": f"{rho:.2f}", "AREC": f"{ba['recall']:.2f}", "APRE": f"{ba['precision']:.2f}", "BF1": f"{bb['f1']:.2f}", "AF1": f"{ba['f1']:.2f}"}.items():
        h = h.replace(f"%%{k}%%", v)
    for k, (p, n) in st.items(): h = h.replace(f"%%N{k}%%", n).replace(f"%%{k}%%", p)
    open(path, "w", encoding="utf-8").write(h)


TEMPLATE = r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Umuhanda Risk Intelligence (SYNTHETIC data)</title><style>
:root{--nv:#0B1F3A;--bg:#EEF2F6;--pn:#fff;--ln:#D9E0E8;--tx:#16222F;--mu:#5E6B7A;--am:#F28C28;--rd:#D64545;--tl:#1FA2A6;--bl:#2F6FA8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.5 "Segoe UI","Helvetica Neue",Arial,sans-serif;font-variant-numeric:tabular-nums}
:focus-visible{outline:3px solid var(--am);outline-offset:2px}
.top{background:var(--nv);color:#fff;padding:12px 24px;display:flex;flex-wrap:wrap;gap:10px 28px;align-items:center}.logo{font-weight:800;font-size:19px;letter-spacing:.04em}.logo i{color:var(--am);font-style:normal}.top small{color:#9FB3C8;display:block;font-weight:400;font-size:12px;letter-spacing:0}
.warn{margin-left:auto;background:var(--am);color:#1b1206;font-weight:700;font-size:12px;padding:5px 10px;border-radius:4px}
nav{background:#fff;border-bottom:1px solid var(--ln);display:flex;gap:2px;padding:0 20px;overflow-x:auto;position:sticky;top:0;z-index:5}nav button{border:0;background:none;padding:12px 16px;font:600 14px inherit;color:var(--mu);border-bottom:3px solid transparent;cursor:pointer;white-space:nowrap}nav button[aria-selected=true]{color:var(--nv);border-color:var(--am)}
.fb{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;padding:10px 24px;background:#fff;border-bottom:1px solid var(--ln);font-size:13px}.fb label{color:var(--mu);display:flex;gap:6px;align-items:center}
select,input[type=number]{border:1px solid #B9C4D0;border-radius:6px;padding:5px 8px;font:inherit;background:#fff;color:var(--tx)}
button.b{border:1px solid var(--nv);background:#fff;color:var(--nv);border-radius:6px;padding:5px 12px;font:600 13px inherit;cursor:pointer}button.b[aria-pressed=true],button.b:hover{background:var(--nv);color:#fff}
main{padding:16px 24px 40px;max-width:1560px;margin:auto}.p[hidden]{display:none}
.kp{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:14px}.k{background:var(--pn);border:1px solid var(--ln);border-radius:10px;padding:12px 16px;border-top:4px solid var(--nv)}.k.a{border-top-color:var(--rd)}.k.t{border-top-color:var(--tl)}.k b{display:block;font-size:30px;line-height:1.15}.k span{color:var(--mu);font-size:12px}.k em{font-style:normal;font-size:12px;font-weight:600}.up{color:var(--rd)}.dn{color:var(--tl)}
.g{display:grid;gap:12px;margin-bottom:12px}.g2{grid-template-columns:1fr 1fr}.g3{grid-template-columns:repeat(3,1fr)}.g21{grid-template-columns:2fr 1fr}
.c{background:var(--pn);border:1px solid var(--ln);border-radius:10px;padding:12px 14px;min-width:0}.c h3{margin:0;font-size:15px}.c .s{color:var(--mu);font-size:12px;margin:1px 0 4px}.so{background:#FFF6E8;border-left:4px solid var(--am);padding:7px 10px;font-size:13px;margin-top:6px;border-radius:0 6px 6px 0}.so b{color:#8A4B00}
.f{display:grid;gap:10px}.f div{background:#F6F9FC;border:1px solid var(--ln);border-radius:8px;padding:10px 12px}.f b{display:block;font-size:15px}.f i{font-style:normal;color:#8A4B00;font-size:13px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:6px 8px;border-bottom:1px solid var(--ln);text-align:right}th:first-child,td:first-child{text-align:left}th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--mu)}tr.hl td{background:#FFF6E8;font-weight:700}
.bar{display:inline-block;height:8px;background:var(--rd);border-radius:4px;vertical-align:middle}.bar.s{background:#B8C6D6}
.pl{display:grid;grid-template-columns:minmax(260px,1fr) 2fr;gap:12px}.pl label{display:flex;justify-content:space-between;font-size:13px;margin:12px 0 2px}input[type=range]{width:100%;accent-color:var(--am)}
.big{font-size:44px;font-weight:800;line-height:1.1;color:var(--nv)}.tx p{margin:6px 0}.tx ul{margin:4px 0 4px 18px;padding:0}
@media(max-width:1000px){.g2,.g3,.g21,.pl{grid-template-columns:1fr}main,.top,.fb{padding-left:12px;padding-right:12px}}
</style></head><body>
<div class="top"><div class="logo">UMUHANDA<i>.</i><small>Road risk intelligence | Rwanda 2022-2025</small></div><div class="warn">SYNTHETIC DATA: simulated, not real police records</div></div>
<nav role="tablist"><button role="tab" aria-selected="true" data-t="brief">Executive brief</button><button role="tab" aria-selected="false" data-t="explore">Explore patterns</button><button role="tab" aria-selected="false" data-t="hot">Hotspot priorities</button><button role="tab" aria-selected="false" data-t="model">Model and value</button><button role="tab" aria-selected="false" data-t="plan">Impact planner</button><button role="tab" aria-selected="false" data-t="meth">Method and limits</button></nav>
<div class="fb" id="fb"><b>Filters</b><label>Year <select id="fy"></select></label><label>Province <select id="fp"></select></label><label>Vehicle <select id="fv"></select></label><label>Lighting <select id="fl"></select></label><button class="b" id="fr">Reset</button><span id="fs" style="color:var(--mu)"></span></div>
<main>
<section class="p" id="brief"><div class="kp"><div class="k"><span>Crashes in view</span><b id="k1">-</b><em id="k1b"></em></div><div class="k a"><span>Serious or fatal</span><b id="k2">-</b><em id="k2b"></em></div><div class="k a"><span>Deaths recorded</span><b id="k3">-</b><em id="k3b"></em></div><div class="k t"><span>Highest-risk segment (n at least 40)</span><b id="k4" style="font-size:20px">-</b><em id="k4b"></em></div></div>
<div class="g g21"><div class="c"><h3>Five findings for decision makers</h3><div class="f">
<div><b>1. Who is hit decides the outcome: %%PED%%% of pedestrian crashes were serious or fatal vs %%CAR%%% for cars</b><i>So what: crossings and speed management protect the highest-severity group.</i></div>
<div><b>2. Danger peaks late: %%LATE%%% serious after 20:00 vs %%MID%%% at midday</b><i>So what: patrols and lighting should follow severity, not only crash volume.</i></div>
<div><b>3. Helmets matter: %%NOH%%% vs %%HEL%%% serious for riders without/with a helmet</b><i>So what: helmet enforcement is the cheapest rider protection.</i></div>
<div><b>4. Outside Kigali a crash is more likely to turn serious: %%OTH%%% vs %%KGL%%%</b><i>So what: emergency response on national corridors (assumption built into the simulation).</i></div>
<div><b>5. The model finds %%AREC%% of serious crashes at %%APRE%% precision (F1 %%AF1%%); without "who was hit" F1 falls to %%BF1%%</b><i>So what: it ranks risk situations; it cannot forecast one crash.</i></div></div></div>
<div class="c"><h3>What drives risk</h3><div class="s">Odds ratio vs the variable average (model on all crashes)</div><div id="drv" style="height:430px"></div></div></div>
<div class="g g2"><div class="c"><h3>Crashes by year and severity</h3><div id="yr" style="height:260px"></div></div><div class="c"><h3>Seasonality: share serious by month</h3><div id="mon" style="height:260px"></div></div></div></section>
<section class="p" id="explore" hidden><div class="g g2"><div class="c"><h3>Volume vs severity by hour</h3><div class="s">Bars = crashes; line = % serious or fatal</div><div id="hr" style="height:300px"></div><div class="so"><b>Read it:</b> volume peaks in the evening rush; the serious share peaks after dark.</div></div>
<div class="c"><h3>Weekday x hour</h3><div class="s">Number of crashes</div><div id="hm" style="height:300px"></div></div></div>
<div class="g g2"><div class="c"><h3>Severity mix by lighting</h3><div class="s">100% stacked</div><div id="sl" style="height:290px"></div></div><div class="c"><h3>Severity mix by weather and road condition</h3><div id="sw" style="height:290px"></div></div></div>
<div class="c"><h3>Risk matrix: primary vehicle x other party</h3><div class="s">% serious or fatal (cells with fewer than 15 crashes left blank)</div><div id="mx" style="height:340px"></div><div class="so"><b>Read it:</b> the darkest cells (any vehicle hitting a pedestrian or bicycle) are where severity concentrates.</div></div></section>
<section class="p" id="hot" hidden><div class="g g21"><div class="c"><h3>Priority matrix: roads</h3><div class="s">x = crashes, y = % serious, bubble = serious crashes (roads with at least 40 crashes)</div><div id="pm" style="height:420px"></div><div class="so"><b>Read it:</b> top-right roads are both frequent and severe: act there first.</div></div>
<div class="c"><h3>Province and district ranking</h3><div class="s">Serious or fatal crashes (bar) and share</div><div id="rk"></div></div></div>
<div class="c"><h3>Crash locations (simulated)</h3><div class="s">Red = serious or fatal. Works offline; positions are sector centres plus random offset.</div><div id="mp" style="height:420px"></div></div></section>
<section class="p" id="model" hidden><div class="kp" id="mk"></div><div class="seg" style="margin-bottom:10px"><button class="b" id="sA" aria-pressed="true">Set A: all factors</button> <button class="b" id="sB" aria-pressed="false">Set B: without "who was hit"</button></div>
<div class="g g2"><div class="c" style="overflow-x:auto"><h3>All models, held-out test set (%%TESTN%% crashes)</h3><div id="mt"></div></div><div class="c"><h3>What the model relies on</h3><div id="mi" style="height:300px"></div></div></div>
<div class="c"><h3>Decision value: choose the alarm threshold by cost</h3><div class="s">Set the relative cost of a missed serious crash and of a false alarm; the dashboard finds the cheapest threshold on the test set.</div>
<div class="pl"><div><label>Cost of a missed serious crash <b id="cfv">5</b></label><input type="range" id="cf" min="1" max="20" value="5"><label>Cost of a false alarm <b id="cpv">1</b></label><input type="range" id="cp" min="1" max="20" value="1"><div class="so" id="co" style="margin-top:14px"></div></div><div id="cc" style="height:300px"></div></div></div></section>
<section class="p" id="plan" hidden><div class="c" style="margin-bottom:12px"><h3>Impact planner: what if we acted?</h3><div class="s">Model-based what-if on the %%N%% simulated crashes (4 years). Coverage = share of eligible crashes where the risk factor is removed. An approximation on synthetic data, not a forecast.</div>
<div class="pl"><div id="ps"></div><div><div class="g g2" style="margin:0"><div class="k t"><span>Serious or fatal crashes averted (4 years)</span><b id="av">-</b><em id="avp"></em></div><div class="k"><span>Value (set your own cost per serious crash)</span><b id="vl">-</b><em><input type="number" id="cv" min="0" placeholder="cost per case" style="width:130px"> per year, if filled</em></div></div><div id="pc" style="height:300px"></div></div></div></div></section>
<section class="p" id="meth" hidden><div class="g g2"><div class="c tx"><h3>Data and permission</h3><p>All %%RAW%% rows are <b>synthetic</b>, generated by our seeded script and approved by our lecturer as a clearly labelled alternative dataset. No real person, plate or crash site. After cleaning: %%N%% crashes.</p><h3 style="margin-top:12px">Method check</h3><p>Planted effects are recovered by the pipeline (rank correlation %%RHO%%). Test scores carry bootstrap intervals of about plus or minus 0.07; model ranking among algorithms is within noise.</p><h3 style="margin-top:12px">Limitations</h3><ul><li>Patterns are our assumptions: this proves the method, not real Rwandan risk.</li><li>No traffic-volume data: shares, not risk per trip.</li><li>Locations and road names are illustrative.</li><li>Alcohol and speeding are scene-assessed.</li><li>Decision support only; never a substitute for judgement.</li></ul></div>
<div class="c" style="overflow-x:auto"><h3>Cleaning log</h3><div id="cl"></div></div></div></section>
</main>
<script id="d" type="application/json">%%DATA%%</script><script>%%PLOTLY%%</script>
<script>(function(){const D=JSON.parse(document.getElementById('d').textContent),R=D.rows,S=D.sim,$=i=>document.getElementById(i);
const NV='#0B1F3A',AM='#F28C28',RD='#D64545',TL='#1FA2A6',BL='#2F6FA8',GR='#E3E9F0',T={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:'#16222F',size:12,family:'Segoe UI,Arial,sans-serif'}},CF={displayModeBar:false,responsive:true};
const f1=n=>n.toLocaleString(),pc=(a,b)=>b?100*a/b:0,uq=k=>[...new Set(R.map(r=>r[k]))].sort();
function op(id,l,lab){$(id).innerHTML='<option value="">'+lab+'</option>'+l.map(v=>'<option>'+v+'</option>').join('')}op('fy',uq('y'),'All');op('fp',uq('p'),'All');op('fv',uq('vp'),'All');op('fl',uq('li'),'All');
const view=()=>{const a=[['y',$('fy').value],['p',$('fp').value],['vp',$('fv').value],['li',$('fl').value]].filter(x=>x[1]);return R.filter(r=>a.every(([k,v])=>String(r[k])===v))};
const grp=(rows,k)=>{const m={};rows.forEach(r=>{const x=m[r[k]]=m[r[k]]||{n:0,s:0};x.n++;x.s+=r.g});return Object.entries(m).map(([a,v])=>({k:a,n:v.n,s:v.s,p:pc(v.s,v.n)}))};
const L=(o)=>({...T,margin:{l:48,r:12,t:10,b:46},xaxis:{gridcolor:GR},yaxis:{gridcolor:GR},...o});
const SEV=['Damage only','Minor injury','Serious/grievous','Fatal'],SC=['#C9D3DE','#7FA8C9',AM,RD];
function stack(div,rows,key,order,pct){const g={};rows.forEach(r=>{(g[r[key]]=g[r[key]]||{})[r.sv]=(g[r[key]][r.sv]||0)+1});const ks=order.filter(k=>g[k]);
 Plotly.react(div,SEV.map((s,i)=>({type:'bar',name:s,x:ks,y:ks.map(k=>{const t=Object.values(g[k]).reduce((a,b)=>a+b,0);return pct?100*(g[k][s]||0)/t:(g[k][s]||0)}),marker:{color:SC[i]}})),L({barmode:'stack',yaxis:{gridcolor:GR,ticksuffix:pct?'%':''},legend:{orientation:'h',y:1.15}}),CF)}
function lift(){const o=[];Object.entries(S.cat).forEach(([c,m])=>{const v=Object.values(m),a=v.reduce((x,y)=>x+y,0)/v.length;Object.entries(m).forEach(([l,w])=>{if(!['Unknown','Not applicable'].includes(l))o.push([c.replace(/_/g,' ')+': '+l,Math.exp(w-a)])})});o.sort((a,b)=>b[1]-a[1]);return o}
function brief(){const v=view(),n=v.length,s=v.filter(r=>r.g).length,dk=v.reduce((a,r)=>a+(r.k||0),0);$('k1').textContent=f1(n);$('k1b').textContent=n===R.length?'all crashes':f1(R.length-n)+' filtered out';
 const rt=pc(s,n);$('k2').textContent=n?rt.toFixed(1)+'%':'-';$('k2b').innerHTML=n?'<span class="'+(rt>D.ov?'up':'dn')+'">'+(rt>=D.ov?'+':'')+(rt-D.ov).toFixed(1)+' pts vs overall '+D.ov.toFixed(1)+'%</span>':'';
 $('k3').textContent=f1(dk);$('k3b').textContent=f1(s)+' serious or fatal crashes';
 const sg={};v.forEach(r=>{const k=r.vp+' hitting '+r.op;const x=sg[k]=sg[k]||{n:0,s:0};x.n++;x.s+=r.g});const b=Object.entries(sg).filter(e=>e[1].n>=40).sort((a,b)=>b[1].s/b[1].n-a[1].s/a[1].n)[0];
 $('k4').textContent=b?b[0]:'-';$('k4b').textContent=b?pc(b[1].s,b[1].n).toFixed(0)+'% serious (n='+b[1].n+')':'';$('fs').textContent=n+' of '+R.length+' crashes';
 if($('brief').hidden)return;const dr=lift().slice(0,10).reverse();
 Plotly.react('drv',[{type:'bar',orientation:'h',x:dr.map(e=>e[1]),y:dr.map(e=>e[0]),marker:{color:AM},text:dr.map(e=>e[1].toFixed(1)+'x'),textposition:'outside',cliponaxis:false}],L({margin:{l:200,r:40,t:5,b:30},yaxis:{automargin:true}}),CF);
 stack('yr',v,'y',uq('y'),false);const m=grp(v,'mo').sort((a,b)=>a.k-b.k);Plotly.react('mon',[{type:'scatter',mode:'lines+markers',x:m.map(e=>['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][e.k-1]),y:m.map(e=>e.p),line:{color:RD,width:3},marker:{size:7}}],L({yaxis:{gridcolor:GR,ticksuffix:'%',rangemode:'tozero'},shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:D.ov,y1:D.ov,line:{dash:'dash',color:NV}}]}),CF)}
function explore(){const v=view(),c=Array(24).fill(0),s=Array(24).fill(0);v.forEach(r=>{c[r.h]++;s[r.h]+=r.g});const H=[...Array(24).keys()];
 Plotly.react('hr',[{type:'bar',x:H,y:c,name:'Crashes',marker:{color:'#B8C6D6'}},{type:'scatter',mode:'lines+markers',x:H,y:c.map((x,i)=>x?pc(s[i],x):null),name:'% serious',yaxis:'y2',line:{color:RD,width:3}}],L({yaxis:{gridcolor:GR,title:'crashes'},yaxis2:{overlaying:'y',side:'right',ticksuffix:'%',rangemode:'tozero',showgrid:false},legend:{orientation:'h',y:1.15},xaxis:{dtick:3}}),CF);
 const z=Array.from({length:7},()=>Array(24).fill(0));v.forEach(r=>z[r.w][r.h]++);Plotly.react('hm',[{type:'heatmap',z:z,x:H,y:['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],colorscale:[[0,'#F2F6FA'],[1,NV]],showscale:false}],L({yaxis:{autorange:'reversed'},xaxis:{dtick:3}}),CF);
 stack('sl',v,'li',['Daylight','Dawn/Dusk','Street-lit night','Dark night'],true);
 const wv=v.map(r=>({...r,wc:r.wx+(r.rc==='Wet'?' + wet road':'')}));stack('sw',wv.map(r=>({...r,wc:r.wc})).map(r=>({...r,cond:r.wc})),'cond',[...new Set(wv.map(r=>r.wc))].sort(),true);
 const vp=['Motorcycle','Car','Minibus/taxi','Bus','Truck','Bicycle'],op=['Pedestrian','Bicycle','Motorcycle','Car','Truck','Bus/minibus','None (single vehicle)'];
 const Z=vp.map(a=>op.map(b=>{const x=v.filter(r=>r.vp===a&&r.op===b);return x.length>=15?pc(x.filter(r=>r.g).length,x.length):null}));
 Plotly.react('mx',[{type:'heatmap',z:Z,x:op,y:vp,colorscale:[[0,'#F2F6FA'],[1,RD]],zmin:0,zmax:70,colorbar:{title:'% serious',thickness:10},text:Z.map(r=>r.map(x=>x==null?'':x.toFixed(0)+'%')),texttemplate:'%{text}',hoverongaps:false}],L({margin:{l:110,r:10,t:10,b:60},yaxis:{autorange:'reversed'}}),CF)}
function hot(){const v=view(),g=grp(v,'rd').filter(e=>e.n>=40);const md=g.length?g.map(e=>e.n).sort((a,b)=>a-b)[Math.floor(g.length/2)]:0;
 Plotly.react('pm',[{type:'scatter',mode:'markers+text',x:g.map(e=>e.n),y:g.map(e=>e.p),text:g.map(e=>e.k.replace(/ \(.*\)/,'')),textposition:'top center',textfont:{size:10},marker:{size:g.map(e=>6+e.s*.35),color:g.map(e=>e.p>D.ov&&e.n>=md?RD:'#7FA8C9'),opacity:.85,line:{color:'#fff',width:1}},hovertemplate:'%{text}<br>%{x} crashes | %{y:.0f}% serious<extra></extra>'}],L({xaxis:{gridcolor:GR,title:'crashes'},yaxis:{gridcolor:GR,title:'% serious',ticksuffix:'%'},shapes:[{type:'line',yref:'paper',x0:md,x1:md,y0:0,y1:1,line:{dash:'dot',color:'#8795A5'}},{type:'line',xref:'paper',x0:0,x1:1,y0:D.ov,y1:D.ov,line:{dash:'dot',color:'#8795A5'}}]}),CF);
 const row=(t,k)=>{const a=grp(v,k).sort((x,y)=>y.s-x.s).slice(0,k==='di'?8:5),mx=Math.max(...a.map(e=>e.s),1);return '<table><tr><th>'+t+'</th><th>Serious</th><th></th><th>Share</th></tr>'+a.map(e=>'<tr><td>'+e.k+'</td><td>'+e.s+'</td><td style="width:40%"><span class="bar" style="width:'+100*e.s/mx+'%"></span></td><td>'+e.p.toFixed(0)+'%</td></tr>').join('')+'</table>'};
 $('rk').innerHTML=row('Province','p')+'<div style="height:10px"></div>'+row('District','di');
 const a=v.filter(r=>!r.g),b=v.filter(r=>r.g),t=(d,c,s,o,n)=>({type:'scattergl',mode:'markers',x:d.map(r=>r.lo),y:d.map(r=>r.la),name:n,marker:{color:c,size:s,opacity:o}});
 Plotly.react('mp',[t(a,'#9DB4CC',5,.45,'Not serious'),t(b,RD,8,.9,'Serious or fatal')],L({margin:{l:46,r:8,t:8,b:36},xaxis:{range:[28.8,30.8],gridcolor:GR,title:'Longitude'},yaxis:{range:[-2.65,-1.25],gridcolor:GR,title:'Latitude',scaleanchor:'x'},legend:{orientation:'h',y:1.05}}),CF)}
let set='A';
function model(){['A','B'].forEach(k=>$('s'+k).setAttribute('aria-pressed',k===set));const R_=D.res[set],bt=R_.test.find(x=>x.model===R_.best),bo=D.boot.filter(b=>b.feature_set===set);
 const ci=m=>{const b=bo.find(x=>x.metric===m);return b?'95% CI '+b.ci_low.toFixed(2)+' to '+b.ci_high.toFixed(2):''};
 $('mk').innerHTML=[['Recall (serious found)',bt.recall,'recall'],['Precision (alarms right)',bt.precision,'precision'],['F1',bt.f1,'f1'],['ROC-AUC',bt.roc_auc,'roc_auc']].map(x=>'<div class="k '+(x[2]==='recall'?'a':'')+'"><span>'+x[0]+' | '+R_.best+'</span><b>'+x[1].toFixed(2)+'</b><em>'+ci(x[2])+'</em></div>').join('');
 let h='<table><tr><th>Model</th><th>Recall</th><th>Precision</th><th>F1</th><th>ROC-AUC</th><th>Missed</th><th>False alarms</th></tr>';R_.test.forEach(r=>h+='<tr class="'+(r.model===R_.best?'hl':'')+'"><td>'+r.model+'</td><td>'+r.recall.toFixed(2)+'</td><td>'+r.precision.toFixed(2)+'</td><td>'+r.f1.toFixed(2)+'</td><td>'+r.roc_auc.toFixed(2)+'</td><td>'+r.fn+'</td><td>'+r.fp+'</td></tr>');$('mt').innerHTML=h+'</table>';
 const im=Object.entries(D.imp[set]).sort((a,b)=>a[1]-b[1]);Plotly.react('mi',[{type:'bar',orientation:'h',x:im.map(e=>e[1]),y:im.map(e=>e[0].replace(/_/g,' ')),marker:{color:BL}}],L({margin:{l:130,r:10,t:5,b:34},yaxis:{automargin:true},xaxis:{gridcolor:GR,title:'drop in PR-AUC when shuffled'}}),CF);cost()}
function cost(){const cf=+$('cf').value,cp=+$('cp').value,ts=D.ts[set];$('cfv').textContent=cf;$('cpv').textContent=cp;const X=[],Y=[];let best=[1e9,0,0,0];
 for(let t=.05;t<=.951;t+=.01){let fn=0,fp=0;ts.y.forEach((y,i)=>{const p=ts.p[i]>=t;if(y&&!p)fn++;else if(!y&&p)fp++});const c=cf*fn+cp*fp;X.push(t);Y.push(c);if(c<best[0])best=[c,t,fn,fp]}
 Plotly.react('cc',[{x:X,y:Y,mode:'lines',line:{color:NV,width:3}},{x:[best[1]],y:[best[0]],mode:'markers',marker:{size:14,color:AM,line:{color:NV,width:2}}}],L({showlegend:false,xaxis:{gridcolor:GR,title:'alarm threshold'},yaxis:{gridcolor:GR,title:'total cost (relative units)'}}),CF);
 $('co').innerHTML='<b>Cheapest threshold: '+best[1].toFixed(2)+'</b>. It misses '+best[2]+' serious crashes and raises '+best[3]+' false alarms. If a miss is worth more, the optimum moves left (more alarms).'}
$('sA').onclick=()=>{set='A';model()};$('sB').onclick=()=>{set='B';model()};$('cf').oninput=cost;$('cp').oninput=cost;
// planner
const IV=[['helmet','Riders without a helmet wear one',r=>r.vp==='Motorcycle'&&r.hm==='No',{helmet_worn:'Yes'}],['light','Dark-night crash sites get street lighting',r=>r.li==='Dark night',{lighting:'Street-lit night'}],['speed','Speeding enforcement removes speeding',r=>r.sp==='Yes',{speeding_suspected:'No'}],['alc','Alcohol checks remove drink-driving',r=>r.al==='Yes',{alcohol_suspected:'No'}]];
const KM={province:'p',lighting:'li',weather:'wx',road_condition:'rc',road_class:'ro',speed_limit:'sl',vehicle_primary:'vp',other_party:'op',helmet_worn:'hm',alcohol_suspected:'al',speeding_suspected:'sp',hour_band:'hb'};
const zr=(r,ov)=>{let z=S.b;Object.keys(S.cat).forEach(k=>{z+=S.cat[k][ov&&ov[k]!==undefined?ov[k]:r[KM[k]]]||0});const a=r.ag==null?S.age.med:r.ag;return z+S.age.w*((a-S.age.mean)/S.age.sc)};
const sg=z=>1/(1+Math.exp(-z));let PR=null;
function prep(){PR=R.map(r=>{const z=zr(r);return{z:z,p:sg(z),d:IV.map(i=>i[2](r)?zr(r,i[3])-z:0)}})}
$('ps').innerHTML=IV.map((i,k)=>'<label>'+i[1]+' <b id="pv'+k+'">0%</b></label><input type="range" id="pr'+k+'" min="0" max="100" value="0">').join('');
function plan(){if(!PR)prep();const c=IV.map((_,k)=>+$('pr'+k).value/100);IV.forEach((_,k)=>$('pv'+k).textContent=Math.round(100*c[k])+'%');
 const base=PR.reduce((a,r)=>a+r.p,0),av=PR.map(r=>{const z=r.z+r.d.reduce((a,d,k)=>a+c[k]*d,0);return r.p-sg(z)}).reduce((a,b)=>a+b,0),one=IV.map((_,k)=>PR.reduce((a,r)=>a+r.p-sg(r.z+c[k]*r.d[k]),0));
 $('av').textContent=av.toFixed(0);$('avp').textContent=(100*av/base).toFixed(1)+'% of modelled serious crashes ('+base.toFixed(0)+')';const v=+$('cv').value;$('vl').textContent=v>0?(v*av/4).toLocaleString(undefined,{maximumFractionDigits:0}):'-';
 Plotly.react('pc',[{type:'bar',orientation:'h',x:one,y:IV.map(i=>i[1]),marker:{color:TL},text:one.map(x=>x.toFixed(0)),textposition:'outside',cliponaxis:false}],L({margin:{l:250,r:40,t:10,b:36},yaxis:{automargin:true,autorange:'reversed'},xaxis:{gridcolor:GR,title:'serious crashes averted, each measure alone'}}),CF)}
IV.forEach((_,k)=>$('pr'+k).oninput=plan);$('cv').oninput=plan;
$('cl').innerHTML='<table><tr><th>Step</th><th>Issue</th><th>Rows</th></tr>'+D.clog.map(r=>'<tr><td>'+r.step+'</td><td style="text-align:left">'+r.issue+'</td><td>'+r.rows_affected+'</td></tr>').join('')+'</table>';
const TB=['brief','explore','hot','model','plan','meth'],RN={brief:brief,explore:explore,hot:hot,model:model,plan:plan,meth:()=>{}};
function show(t){TB.forEach(x=>{$(x).hidden=x!==t;$('t-'+x)?0:0});document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-selected',b.dataset.t===t));$('fb').style.display=['brief','explore','hot'].includes(t)?'':'none';RN[t]()}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>show(b.dataset.t));
['fy','fp','fv','fl'].forEach(i=>$(i).onchange=()=>{const t=document.querySelector('nav [aria-selected=true]').dataset.t;RN[t]()});$('fr').onclick=()=>{['fy','fp','fv','fl'].forEach(i=>$(i).value='');const t=document.querySelector('nav [aria-selected=true]').dataset.t;RN[t]()};
show('brief');brief();})();</script></body></html>'''
