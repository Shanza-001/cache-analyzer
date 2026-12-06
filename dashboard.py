"""Interactive cache dashboard using ONLY Python's standard library (no pandas, no streamlit).
Run:  python dashboard.py      then open http://localhost:8000 (it tries to open it for you)."""
import json
import random
import sys
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from experiments.common import standard_traces
from src import trace as T
from src.cache import Cache
from src.classify3c import classify
from src.prefetch import PrefetchCache
from src.twolevel import TwoLevel

print("Generating workloads...")
TRACES = standard_traces()
TRACES["sequential"] = list(T.gen_sequential(50000))
TRACES["stride 128B"] = list(T.gen_strided(30000, 128))
TRACES["matmul tiled"] = list(T.gen_matmul(32, "tiled", tile=8))
LOCK = threading.Lock()                      # the simulators use the global random generator


def too_small(size, block, assoc):
    return size < block * assoc


def api_workloads(q):
    out = []
    for name in sorted(TRACES):
        t = TRACES[name]
        out.append({"name": name, "accesses": len(t), "writes": sum(1 for w, _ in t if w)})
    return {"workloads": out}


@lru_cache(maxsize=256)
def single_cached(wl, size_kb, block, assoc, policy, wmode, degree, hit, mem):
    size = size_kb * 1024
    if too_small(size, block, assoc):
        return {"error": "This cache is too small for that block size and associativity. "
                         "Increase the size, or reduce the block size or the ways."}
    wb = wmode.startswith("write-back")
    wa = not wmode.endswith("no-allocate")
    trace = TRACES[wl]
    with LOCK:
        random.seed(7)
        c = PrefetchCache("L1", size, block, assoc, policy=policy, write_back=wb,
                          write_allocate=wa, hit_time=hit, degree=degree)
        for w, a in trace:
            c.access(a, w)
    r = classify(size, block, assoc, trace, policy="FIFO" if policy == "FIFO" else "LRU")
    return {"miss_rate": c.miss_rate, "hits": c.hits, "misses": c.misses,
            "amat": hit + c.miss_rate * mem, "mem_reads": c.mem_reads, "mem_writes": c.mem_writes,
            "writebacks": c.writebacks, "degree": degree, "pf_issued": c.pf_issued,
            "pf_useful": c.pf_useful, "pf_accuracy": c.accuracy,
            "c3": {"compulsory": r["compulsory"], "capacity": r["capacity"], "conflict": r["conflict"]}}


def api_single(q):
    return single_cached(q["wl"], int(q["size_kb"]), int(q["block"]), int(q["assoc"]), q["policy"],
                         q["wmode"], int(q["degree"]), int(q["hit"]), int(q["mem"]))


@lru_cache(maxsize=64)
def sweep_cached(wl, block, policy):
    sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    series = []
    for a in (1, 2, 4, 8):
        vals = []
        for kb in sizes:
            if kb * 1024 < block * a:
                vals.append(None)
                continue
            with LOCK:
                random.seed(7)
                c = Cache("L1", kb * 1024, block, a, policy=policy)
                for w, ad in TRACES[wl]:
                    c.access(ad, w)
            vals.append(round(100 * c.miss_rate, 3))
        series.append({"name": f"{a}-way", "values": vals})
    return {"sizes": [f"{s} KB" for s in sizes], "series": series}


def api_sweep(q):
    return sweep_cached(q["wl"], int(q["block"]), q["policy"])


@lru_cache(maxsize=256)
def hier_cached(wl, size_kb, block, assoc, l2_kb, l2_ways, l2_time, hit, mem):
    l1, l2 = size_kb * 1024, l2_kb * 1024
    if too_small(l1, block, assoc) or too_small(l2, block, l2_ways):
        return {"error": "One of the caches is too small for that block size and associativity."}
    rows = []
    for pol in ("NINE", "INCLUSIVE", "EXCLUSIVE"):
        h = TwoLevel(l1, l2, block, assoc, l2_ways, pol, hit, l2_time)
        for w, a in TRACES[wl]:
            h.access(a, w)
        rows.append({"policy": pol, "l1_miss": 100 * h.l1_miss_rate, "l2_miss": 100 * h.l2_local_miss_rate,
                     "mem_reads": h.mem_reads, "mem_writes": h.mem_writes,
                     "amat": h.amat(mem), "back_inv": h.back_invalidations})
    return {"rows": rows}


def api_hier(q):
    return hier_cached(q["wl"], int(q["size_kb"]), int(q["block"]), int(q["assoc"]),
                       int(q["l2_kb"]), int(q["l2_ways"]), int(q["l2_time"]), int(q["hit"]), int(q["mem"]))


ROUTES = {"/api/workloads": api_workloads, "/api/single": api_single,
          "/api/sweep": api_sweep, "/api/hier": api_hier}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cache Analyzer</title>
<style>
:root{--bg:#fff;--panel:#f4f6f8;--fg:#1b1f24;--muted:#5b6570;--line:#d5d9de;--accent:#2563eb;--grid:#e6e9ed}
@media(prefers-color-scheme:dark){:root{--bg:#14171a;--panel:#1d2126;--fg:#e8eaed;--muted:#9aa4af;--line:#343a41;--accent:#6ea8fe;--grid:#2a3036}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,"Segoe UI",Arial,sans-serif}
header{padding:12px 20px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:18px;margin:0}
.sub{color:var(--muted);font-size:12.5px}
.layout{display:flex;min-height:calc(100vh - 56px)}
aside{width:260px;flex:none;padding:6px 16px 16px;background:var(--panel);border-right:1px solid var(--line)}
main{flex:1;padding:14px 20px;min-width:0}
label{display:block;font-size:12px;color:var(--muted);margin:10px 0 3px}
select,input{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit}
h3{font-size:11.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:18px 0 0}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin-bottom:14px;flex-wrap:wrap}
.tab{padding:8px 14px;border:0;background:none;color:var(--muted);cursor:pointer;font:inherit;border-bottom:2px solid transparent}
.tab.on{color:var(--fg);border-bottom-color:var(--accent);font-weight:600}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:10px;margin-bottom:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:9px 12px}
.card span{font-size:12px;color:var(--muted)}
.card b{display:block;font-size:20px;margin-top:1px;font-variant-numeric:tabular-nums}
.chart{max-width:760px}
table{border-collapse:collapse;width:100%;margin:10px 0;max-width:900px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--muted);font-weight:600;font-size:12.5px}
th:first-child,td:first-child{text-align:left}
.note{color:var(--muted);font-size:12.5px;margin:8px 0;max-width:760px}
.err{background:#fde8e8;color:#9b1c1c;padding:10px 12px;border-radius:8px;max-width:760px}
@media(prefers-color-scheme:dark){.err{background:#3a1d1d;color:#f5b5b5}}
h2{font-size:15px;margin:18px 0 4px}
svg text{fill:var(--fg);font-size:12px}
@media(max-width:760px){.layout{flex-direction:column}aside{width:auto;border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body>
<header><h1>Multi-Level Cache Performance Analyzer</h1>
<div class="sub">Every number comes from a real simulation of the selected program. <span id="status"></span></div></header>
<div class="layout">
<aside>
<h3>Workload</h3>
<label for="wl">Program</label><select id="wl"></select>
<div class="note" id="wlinfo"></div>
<h3>L1 cache</h3>
<label for="size_kb">Size (KB)</label><select id="size_kb"></select>
<label for="block">Block size (bytes)</label><select id="block"></select>
<label for="assoc">Associativity (ways)</label><select id="assoc"></select>
<label for="policy">Replacement policy</label><select id="policy"></select>
<label for="wmode">Write policy</label><select id="wmode"></select>
<label for="degree">Next-line prefetch degree</label><select id="degree"></select>
<label for="hit">L1 hit time (cycles)</label><input id="hit" type="number" min="1" max="10" value="1">
<label for="mem">Memory time (cycles)</label><input id="mem" type="number" min="10" max="1000" value="100">
</aside>
<main>
<div class="tabs">
<button class="tab on" data-tab="single">Single cache</button>
<button class="tab" data-tab="sweep">Sweep cache size</button>
<button class="tab" data-tab="hier">L1 + L2 hierarchy</button></div>
<div id="pane-single"></div>
<div id="pane-sweep" hidden></div>
<div id="pane-hier" hidden>
<div style="display:flex;gap:12px;flex-wrap:wrap;max-width:760px">
<div style="flex:1;min-width:140px"><label for="l2_kb">L2 size (KB)</label><select id="l2_kb"></select></div>
<div style="flex:1;min-width:140px"><label for="l2_ways">L2 associativity</label><select id="l2_ways"></select></div>
<div style="flex:1;min-width:140px"><label for="l2_time">L2 hit time (cycles)</label><input id="l2_time" type="number" min="2" max="50" value="10"></div></div>
<div class="note">L1 uses the sidebar size, block size, ways and hit time. This tab always models LRU with write-back; the replacement, write and prefetch settings apply only to the first two tabs.</div>
<div id="hier-out"></div></div>
</main></div>
<script>
const $=id=>document.getElementById(id);
const PAL=["#2563eb","#e8710a","#16a34a","#dc2626","#7c3aed","#0891b2"];
const OPTS={size_kb:[1,2,4,8,16,32,64,128],block:[16,32,64,128,256],assoc:[1,2,4,8,16],
 policy:["LRU","FIFO","RANDOM","PLRU"],wmode:["write-back + allocate","write-through + allocate","write-through + no-allocate"],
 degree:[0,1,2,4],l2_kb:[4,8,16,32,64,128,256],l2_ways:[2,4,8,16]};
const DEF={size_kb:4,block:32,assoc:2,policy:"LRU",wmode:"write-back + allocate",degree:0,l2_kb:16,l2_ways:8};
const IDS=["wl","size_kb","block","assoc","policy","wmode","degree","hit","mem","l2_kb","l2_ways","l2_time"];
let tab="single",token=0,timer=null;
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
function fmt(v){if(v==null)return"-";const a=Math.abs(v);if(a>=1e6)return(v/1e6).toFixed(1)+"M";if(a>=1e4)return(v/1e3).toFixed(0)+"k";return Number.isInteger(v)?String(v):v.toFixed(2);}
function num(v){return Number(v).toLocaleString("en-US");}
function niceStep(x){const p=Math.pow(10,Math.floor(Math.log10(x)));const f=x/p;return(f<=1?1:f<=2?2:f<=5?5:10)*p;}
function chart(o){
 const W=o.W||640,H=330,m={l:58,r:16,t:34,b:54},iw=W-m.l-m.r,ih=H-m.t-m.b;
 const all=o.series.flatMap(s=>s.values).filter(v=>v!=null);
 let max=Math.max(0,...all);if(max<=0)max=1;
 const step=niceStep(max/5),nt=Math.ceil(max/step-1e-9),top=nt*step;
 const y=v=>m.t+ih-(v/top)*ih,n=o.labels.length,band=iw/n;
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(o.title||"chart")}">`;
 for(let i=0;i<=nt;i++){const v=i*step;s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${m.l-6}" y="${y(v)+4}" text-anchor="end">${fmt(v)}</text>`;}
 o.labels.forEach((l,i)=>{s+=`<text x="${m.l+band*(i+.5)}" y="${H-m.b+16}" text-anchor="middle">${esc(l)}</text>`;});
 if(o.kind==="bar"){
  const k=o.series.length,bw=Math.min(46,band*.8/k);
  o.series.forEach((se,si)=>se.values.forEach((v,i)=>{if(v==null)return;
   const x=m.l+band*(i+.5)-bw*k/2+bw*si,col=o.barColors?o.barColors[i]:PAL[si%PAL.length];
   s+=`<rect x="${x}" y="${y(v)}" width="${bw-2}" height="${Math.max(0,y(0)-y(v))}" fill="${col}" rx="2"><title>${esc(se.name)} / ${esc(o.labels[i])}: ${fmt(v)}</title></rect>`;}));
 }else{
  o.series.forEach((se,si)=>{const col=PAL[si%PAL.length];let d="",pen=false;
   se.values.forEach((v,i)=>{if(v==null){pen=false;return;}d+=(pen?"L":"M")+(m.l+band*(i+.5))+" "+y(v)+" ";pen=true;});
   s+=`<path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>`;
   se.values.forEach((v,i)=>{if(v!=null)s+=`<circle cx="${m.l+band*(i+.5)}" cy="${y(v)}" r="3.5" fill="${col}"><title>${esc(se.name)} / ${esc(o.labels[i])}: ${fmt(v)}</title></circle>`;});});
 }
 s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${y(0)}" y2="${y(0)}" stroke="var(--muted)"/>`;
 if(o.yTitle)s+=`<text x="14" y="${m.t+ih/2}" text-anchor="middle" transform="rotate(-90 14 ${m.t+ih/2})" style="fill:var(--muted)">${esc(o.yTitle)}</text>`;
 if(o.xTitle)s+=`<text x="${m.l+iw/2}" y="${H-8}" text-anchor="middle" style="fill:var(--muted)">${esc(o.xTitle)}</text>`;
 if(o.series.length>1||o.legend){let x=m.l;(o.legend||o.series.map((q,i)=>({name:q.name,color:PAL[i%PAL.length]}))).forEach(it=>{
   s+=`<rect x="${x}" y="8" width="11" height="11" fill="${it.color}" rx="2"/><text x="${x+16}" y="18">${esc(it.name)}</text>`;x+=22+it.name.length*7;});}
 return s+"</svg>";
}
function cards(list){return`<div class="cards">`+list.map(c=>`<div class="card"><span>${esc(c[0])}</span><b>${esc(c[1])}</b></div>`).join("")+`</div>`;}
const RENDER={
 single(d){const el=$("pane-single");
  if(d.error){el.innerHTML=`<div class="err">${esc(d.error)}</div>`;return;}
  const c3=d.c3,colors=["#2563eb","#e8710a","#16a34a"];
  let h=cards([["Miss rate",(100*d.miss_rate).toFixed(2)+"%"],["Hits / misses",num(d.hits)+" / "+num(d.misses)],
   ["AMAT (cycles)",d.amat.toFixed(2)],["Memory reads",num(d.mem_reads)],["Memory writes",num(d.mem_writes)]]);
  if(d.degree)h+=`<div class="note">Prefetcher: issued ${num(d.pf_issued)}, useful ${num(d.pf_useful)}, accuracy ${(100*d.pf_accuracy).toFixed(1)}%</div>`;
  h+=`<h2>Why do the misses happen? (3C classification)</h2><div class="chart">`+chart({kind:"bar",title:"3C miss classification",labels:["compulsory","capacity","conflict"],
   series:[{name:"misses",values:[c3.compulsory,c3.capacity,c3.conflict]}],barColors:colors,yTitle:"misses"})+`</div>`;
  h+=`<div class="note"><b>Compulsory</b> = first touch of a block. <b>Capacity</b> = the cache is too small. <b>Conflict</b> = too many blocks fight for one set, so more ways would help. Classification uses LRU (or FIFO), even if you chose RANDOM or PLRU.</div>`;
  el.innerHTML=h;},
 sweep(d){const el=$("pane-sweep");
  let h=`<div class="note">Miss rate for caches of different sizes and associativities on the selected program, using the sidebar block size and replacement policy.</div><div class="chart">`+
   chart({kind:"line",title:"Miss rate vs cache size",labels:d.sizes,series:d.series,yTitle:"Miss rate (%)",xTitle:"L1 size"})+`</div>`;
  h+=`<table><tr><th>Size</th>`+d.series.map(s=>`<th>${esc(s.name)}</th>`).join("")+`</tr>`+
   d.sizes.map((sz,i)=>`<tr><td>${esc(sz)}</td>`+d.series.map(s=>`<td>${s.values[i]==null?"-":s.values[i].toFixed(2)+"%"}</td>`).join("")+`</tr>`).join("")+`</table>`;
  el.innerHTML=h;},
 hier(d){const el=$("hier-out");
  if(d.error){el.innerHTML=`<div class="err">${esc(d.error)}</div>`;return;}
  const labels=d.rows.map(r=>r.policy);
  let h=`<table><tr><th>L2 policy</th><th>L1 miss %</th><th>L2 local miss %</th><th>Memory reads</th><th>Memory writes</th><th>AMAT</th><th>Back-invalidations</th></tr>`+
   d.rows.map(r=>`<tr><td>${r.policy}</td><td>${r.l1_miss.toFixed(2)}</td><td>${r.l2_miss.toFixed(2)}</td><td>${num(r.mem_reads)}</td><td>${num(r.mem_writes)}</td><td>${r.amat.toFixed(2)}</td><td>${num(r.back_inv)}</td></tr>`).join("")+`</table>`;
  h+=`<div style="display:flex;gap:16px;flex-wrap:wrap"><div class="chart" style="flex:1;min-width:300px">`+chart({W:420,kind:"bar",title:"Memory reads by L2 policy",labels,series:[{name:"memory reads",values:d.rows.map(r=>r.mem_reads)}],yTitle:"Reads from main memory"})+
   `</div><div class="chart" style="flex:1;min-width:300px">`+chart({W:420,kind:"bar",title:"AMAT by L2 policy",labels,series:[{name:"AMAT",values:d.rows.map(r=>r.amat)}],yTitle:"AMAT (cycles)"})+`</div></div>`;
  h+=`<div class="note">Exclusive treats L1 + L2 as one big cache, so it wins when L2 is small. Inclusive wastes L2 space on copies of L1 but makes coherence simpler. When L2 is large enough for the whole working set, all three agree.</div>`;
  el.innerHTML=h;}
};
function params(){const p=new URLSearchParams();IDS.forEach(i=>p.set(i,$(i).value));return p.toString();}
function refresh(){clearTimeout(timer);timer=setTimeout(run,150);}
async function run(){
 const my=++token;$("status").textContent="Simulating...";
 try{const r=await fetch(`/api/${tab}?`+params());const d=await r.json();
  if(my!==token)return;$("status").textContent="";RENDER[tab](d);
 }catch(e){if(my===token){$("status").textContent="Error: "+e;}}
}
function fill(id,arr){$(id).innerHTML=arr.map(v=>`<option value="${esc(v)}"${v===DEF[id]?" selected":""}>${esc(v)}</option>`).join("");}
async function init(){
 Object.keys(OPTS).forEach(k=>fill(k,OPTS[k]));
 const w=await (await fetch("/api/workloads")).json();
 $("wl").innerHTML=w.workloads.map(x=>`<option value="${esc(x.name)}"${x.name==="matmul ikj"?" selected":""}>${esc(x.name)}</option>`).join("");
 const info=()=>{const x=w.workloads.find(q=>q.name===$("wl").value);$("wlinfo").textContent=num(x.accesses)+" accesses, "+num(x.writes)+" writes";};
 info();$("wl").addEventListener("change",info);
 IDS.forEach(i=>{$(i).addEventListener(i==="hit"||i==="mem"||i==="l2_time"?"input":"change",refresh);});
 document.querySelectorAll(".tab").forEach(b=>b.onclick=()=>{
  tab=b.dataset.tab;document.querySelectorAll(".tab").forEach(t=>t.classList.toggle("on",t===b));
  ["single","sweep","hier"].forEach(n=>$("pane-"+n).hidden=(n!==tab));run();});
 run();
}
init();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.reply(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        fn = ROUTES.get(url.path)
        if fn is None:
            self.reply(404, b"not found", "text/plain")
            return
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            data = fn(q)
        except Exception as e:                       # show the problem in the page instead of crashing
            data = {"error": f"{type(e).__name__}: {e}"}
        self.reply(200, json.dumps(data).encode("utf-8"), "application/json")


def main():
    import os
    cloud = "PORT" in os.environ                      # Render sets PORT; your PC does not
    host = "0.0.0.0" if cloud else "127.0.0.1"
    port = int(os.environ.get("PORT", 8000))
    while True:
        try:
            server = ThreadingHTTPServer((host, port), Handler)
            break
        except OSError:
            if cloud:
                raise
            port += 1
            if port > 8020:
                sys.exit("No free port between 8000 and 8020.")
    url = f"http://localhost:{port}"
    print(f"\nDashboard running at {url}")
    print("Leave this window open. Press Ctrl + C to stop.\n")
    if not cloud:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()