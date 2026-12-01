"""Išmanioji šiltnamio augalų (pomidorų ir agurkų) auginimo ir diagnostikos sistema – paleidžiama programa (be Jupyter).

Paleidimas (Anaconda Prompt, aplanke, kuriame yra šis failas, Pomidoru_siltnamio_DI_sistema.ipynb, data/ ir models/):
    python programa.py
Programa atidaro naršyklę adresu http://127.0.0.1:8765 . Sustabdyti: Ctrl+C.
Prieš pirmą paleidimą turi būti apmokyti modeliai:  python paleisti_notebooka.py

Programa tik rekomendacinio pobūdžio ir nepakeičia agronomo konsultacijos.
Autoriai: Asta Prielaidienė, Giedrė Andrulienė, Ieva Sakalauskaitė, Jurgita Tamošiūnaitė - Amirova.
Kuriant programą naudotas dirbtinis intelektas."""
import base64, io, json, os, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                                     # data/, models/ ir duomenų bazės ieškoma šalia šio failo
NB_PATH = HERE / "Pomidoru_siltnamio_DI_sistema.ipynb"
PORT = int(os.environ.get("PORT", "8765"))

if not NB_PATH.exists():
    sys.exit(f"Nerastas {NB_PATH.name}. Padėkite jį į tą patį aplanką kaip programa.py.")
need = [Path("models/leaf_classifier.joblib"), Path("models/cucumber_leaf_classifier.joblib")]
if not all(p.exists() for p in need):
    sys.exit("Nerasti apmokyti modeliai (aplankas models/). Pirmiausia paleiskite:  python paleisti_notebooka.py")

# ── Variklis: ta pati logika kaip notebook'e (duomenų bazė, tekstai, savybės, vertinimas, patarėjas) ──
G = {"__name__": "greenhouse_engine"}
_nb = json.load(open(NB_PATH, encoding="utf-8"))
for _c in _nb["cells"]:
    _src = "".join(_c["source"])
    if _c["cell_type"] == "code" and _src.lstrip().startswith(("# ── 0.", "# ── 1.", "# ── 2.", "# ── 3.", "# ── 4.", "# ── 6.")):   # be mokymo (5) ir sąsajos
        exec(compile(_src, "<variklis>", "exec"), G)
systems = G["systems"]
for s_ in systems.values():
    s_.vision_eval.model.set_params(n_jobs=1)
import numpy as np
from PIL import Image
InputError, lesion_overlay, METRICS = G["InputError"], G["lesion_overlay"], G["METRICS"]

WEB_TXT = {
 "lt": {"hero_sub": "Nufotografuokite lapą, įveskite šiltnamio rodiklius – ir gaukite patarimų.", "web_drop": "📷 Nutempkite nuotrauką čia arba spustelėkite, kad pasirinktumėte failą",
        "web_reset": "Išvalyti", "hist_short": "📜 Istorija", "ph_text": "Čia pasirodys rezultatai: įveskite rodiklius ir (ar) įkelkite nuotrauką, tada spauskite „Analizuoti“.",
        "mood_good": "Atrodo, augalams gera!", "mood_warn": "Yra ką pataisyti", "mood_bad": "Reikia skubios priežiūros",
        "mood_sub_good": "Tęskite įprastą priežiūrą.", "mood_sub_warn": "Peržiūrėkite patarimus žemiau.", "mood_sub_bad": "Skubiai peržiūrėkite rekomendacijas.",
        "model_line": "Nuotraukų modelis: {src} ({n} vaizdų), tikslumas bandomojoje aibėje – {acc}.", "src_real": "apmokytas su realiais vaizdais", "src_synth": "apmokytas su sintetiniais vaizdais",
        "wait": "Analizuojama…", "srv_err": "Nepavyko susisiekti su programa. Ar ji vis dar veikia?"},
 "en": {"hero_sub": "Snap a leaf, enter your greenhouse readings – and get advice.", "web_drop": "📷 Drop a photo here or click to choose a file", "web_reset": "Clear",
        "hist_short": "📜 History", "ph_text": "Your results will appear here: enter readings and / or upload a photo, then press “Analyze”.",
        "mood_good": "Your plants look happy!", "mood_warn": "A few things to fix", "mood_bad": "Needs attention soon",
        "mood_sub_good": "Keep up the routine care.", "mood_sub_warn": "Have a look at the advice below.", "mood_sub_bad": "Review the recommendations soon.",
        "model_line": "Photo model: {src} ({n} images), accuracy on the held-out set – {acc}.", "src_real": "trained on real images", "src_synth": "trained on synthetic images",
        "wait": "Analyzing…", "srv_err": "Could not reach the program. Is it still running?"},
}
TXT_ALL = {lg: {**G["TXT"][lg], **WEB_TXT[lg]} for lg in ("lt", "en")}
LOCK = threading.Lock()
jdump = lambda o: json.dumps(o, ensure_ascii=False, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)).encode("utf-8")

def init_payload():
    crops = {}
    for c, S in systems.items():
        m = S.vision_eval.meta
        crops[c] = {"stages": S.env_eval.stages(), "classes": [str(x) for x in S.vision_eval.classes],
                    "meta": {"trained_on": m.get("trained_on", "synthetic"), "n_train": m.get("n_train", 0), "test_acc": float(m.get("test_acc", 0))}}
    return {"txt": TXT_ALL, "short": G["CLASS_SHORT"], "units": G["UNITS"], "authors": G["AUTHORS"], "crops": crops}

def serialize(c, img):
    out = {"mode": c.mode, "intent": c.intent, "query": c.query, "consultation_id": c.consultation_id, "findings": c.findings, "actions": c.actions,
           "tips": {"water": c.water_tips, "fert": c.fert_tips, "prot": c.prot_tips, "pest": c.pest_tips}, "env": None, "vision": None, "overlay": None}
    if c.env:
        out["env"] = {"stage": c.env.stage, "overall": c.env.overall,
                      "metrics": [{"metric": m.metric, "value": m.value, "lo": m.lo, "hi": m.hi, "status": m.status} for m in c.env.metrics]}
    if c.vision:
        v = c.vision; out["vision"] = {"label": v.label, "confidence": v.confidence, "probs": v.probs, "flags": v.flags, "error": v.error}
        if img is not None and not v.error:
            buf = io.BytesIO(); Image.fromarray(lesion_overlay(img)).save(buf, "PNG"); out["overlay"] = base64.b64encode(buf.getvalue()).decode()
    return out

def analyze(req):
    S = systems.get(req.get("crop", "tomato"))
    if S is None: return {"error": {"key": "err_read", "kw": {}}}
    lg, stage, query = req.get("lang", "lt"), req.get("stage") or "zydejimas", req.get("query") or ""
    values = {m: (req.get("values") or {}).get(m, "") for m in METRICS}
    env_filled = any(str(v or "").strip() for v in values.values())
    img = None
    if req.get("image"):
        try:
            raw = base64.b64decode(req["image"].split(",", 1)[-1]); img = Image.open(io.BytesIO(raw)); img.draft("RGB", (1024, 1024)); img = img.convert("RGB")
        except Exception:
            return {"error": {"key": "err_read", "kw": {}}}
    if not env_filled and img is None: return {"error": {"key": "err_need_any", "kw": {}}}
    try:
        with LOCK:
            if env_filled and img is not None: c = S.run_combined_mode(stage, values, img, None, query, True, lg, image_name="upload")
            elif env_filled: c = S.run_environment_mode(stage, values, None, query, True, lg)
            else: c = S.run_vision_mode(img, None, query, True, lg, image_name="upload")
    except InputError as e:
        return {"error": {"key": e.key, "kw": e.kw}}
    return serialize(c, img)

UI_HTML = r'''<!doctype html>
<html lang="lt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Šiltnamio augalų sistema</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#f6f4ee;--card:#fff;--ink:#1d2a1f;--mut:#5d6b60;--line:#e2dfd3;--acc:#2f7d3a;--acc2:#d6402b;--warn:#fff3cd;--warnb:#e0a800;--info:#e6f1fb;--infob:#378add;--ok:#2e7d32;--w:#d9730d;--bad:#c62828;
 box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141a15;--card:#1d261f;--ink:#e8efe6;--mut:#9fb0a2;--line:#2d392f;--acc:#6fcf7a;--acc2:#ff7a63;--warn:#3b3214;--warnb:#c99a1e;--info:#13283a;--infob:#5aa5e8;--ok:#6fcf7a;--w:#f0a050;--bad:#ff7a7a}}
:root[data-theme="dark"]{--bg:#141a15;--card:#1d261f;--ink:#e8efe6;--mut:#9fb0a2;--line:#2d392f;--acc:#6fcf7a;--acc2:#ff7a63;--warn:#3b3214;--warnb:#c99a1e;--info:#13283a;--infob:#5aa5e8;--ok:#6fcf7a;--w:#f0a050;--bad:#ff7a7a}
html{scroll-padding-top:env(safe-area-inset-top,0px)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Nunito",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1240px;margin:0 auto;padding:16px}
header{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1{font-size:1.35rem;margin:0}h2{font-size:1.05rem;margin:0 0 8px}h3{font-size:.95rem;margin:10px 0 4px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin:12px 0}
.note{border-left:4px solid;border-radius:8px;padding:8px 12px;margin:8px 0;font-size:.9rem}
.warn{background:var(--warn);border-color:var(--warnb)}.info{background:var(--info);border-color:var(--infob)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:999px;overflow:hidden;background:var(--card)}
.seg button{border:0;background:none;color:var(--ink);padding:8px 14px;font:inherit;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--acc);color:#fff}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;margin-top:8px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
label.f{display:flex;flex-direction:column;font-size:.85rem;color:var(--mut);gap:3px}
input,select,textarea{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px}
textarea{width:100%;min-height:56px;resize:vertical}
.btn{border:0;border-radius:10px;padding:10px 18px;font:inherit;font-weight:600;cursor:pointer;background:var(--acc2);color:#fff}
.btn.sec{background:none;color:var(--ink);border:1px solid var(--line)}
.drop{border:2px dashed var(--line);border-radius:12px;padding:16px;text-align:center;cursor:pointer;color:var(--mut)}
.drop.over{border-color:var(--acc);background:var(--info)}.drop img{max-height:180px;max-width:100%;border-radius:8px}



.chip{font-weight:700}.ok{color:var(--ok)}.low{color:var(--w)}.high{color:var(--bad)}.missing{color:var(--mut)}
.optimal{color:var(--ok)}.warning{color:var(--w)}.critical{color:var(--bad)}
.tbl{width:100%;border-collapse:collapse;font-size:.9rem}.tbl td,.tbl th{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line)}
.tip{border-left:4px solid var(--acc);padding:2px 12px;margin:8px 0}.tip.p{border-color:#8e44ad}.tip.w{border-color:#1565c0}.tip.k{border-color:#b45309}.tip ul{margin:4px 0;padding-left:18px}
.vis{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end}.vis canvas{width:128px;height:128px;border-radius:8px;border:1px solid var(--line)}
.bar{display:flex;align-items:center;gap:8px;font-size:.8rem}.bar i{display:block;height:10px;background:var(--acc);border-radius:5px}
.bar span:first-child{width:92px;color:var(--mut)}.err{color:var(--bad);font-weight:600}
.hero{position:relative;overflow:hidden;border-radius:22px;padding:18px 20px 22px;margin:4px 0 14px;color:#fff;background:linear-gradient(135deg,#2f7d3a 0%,#5aab5e 55%,#e8a33d 130%)}
.hero h1{font-size:1.45rem;margin:0 0 4px;font-weight:800;padding-right:96px}.hero p{margin:0 110px 0 0;opacity:.95}
.hero .em{position:absolute;right:14px;bottom:-4px;font-size:2.6rem;letter-spacing:2px;transform-origin:bottom center;animation:sway 4s ease-in-out infinite}
@keyframes sway{50%{transform:rotate(4deg) translateY(-3px)}}
.hero .seg{position:absolute;top:12px;right:12px;background:rgba(255,255,255,.2);border-color:rgba(255,255,255,.45)}.hero .seg button{color:#fff}.hero .seg button[aria-pressed=true]{background:#fff;color:#2f7d3a}
.crops{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.crops button{display:flex;align-items:center;gap:10px;border:2px solid var(--line);background:var(--card);color:var(--ink);border-radius:16px;padding:10px 14px;font:inherit;font-weight:800;cursor:pointer;transition:.2s}
.crops .big{font-size:2rem;transition:transform .25s}.crops button:hover .big{transform:scale(1.2) rotate(-6deg)}
.crops button[aria-pressed=true]{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 14%,var(--card));box-shadow:0 4px 14px rgba(47,125,58,.2)}
.card{border-radius:18px;animation:pop .35s ease both}@keyframes pop{from{opacity:0;transform:translateY(8px)}}
.btn{border-radius:14px;box-shadow:0 3px 0 rgba(0,0,0,.2);transition:transform .1s,filter .15s}.btn:hover{filter:brightness(1.08)}.btn:active{transform:translateY(2px);box-shadow:none}
.drop{transition:.2s}.drop:hover{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 8%,transparent)}
.mood{display:flex;align-items:center;gap:14px;border-radius:18px;padding:12px 18px;margin:12px 0 0;color:#fff;font-weight:800;font-size:1.15rem;animation:pop .35s ease both}
.mood .face{font-size:2.6rem;display:inline-block;animation:bounce 1.1s ease 2}@keyframes bounce{40%{transform:translateY(-10px) scale(1.12)}}
.mood small{display:block;font-weight:600;opacity:.95;font-size:.85rem}
.mood.good{background:linear-gradient(135deg,#2e9a4a,#7cc576)}.mood.warn{background:linear-gradient(135deg,#d9820f,#f0bf4a)}.mood.bad{background:linear-gradient(135deg,#c0392b,#e8735a)}
.g{margin:12px 0}.gh{display:flex;justify-content:space-between;gap:8px;font-weight:700;font-size:.92rem}
.gt{position:relative;height:12px;border-radius:8px;background:var(--line);margin:8px 0 3px}
.gt .band{position:absolute;top:0;bottom:0;border-radius:8px;background:color-mix(in srgb,var(--ok) 45%,transparent);border:1px solid var(--ok)}
.gt .dot{position:absolute;top:-4px;width:20px;height:20px;border-radius:50%;margin-left:-10px;background:var(--mut);border:3px solid var(--card);box-shadow:0 1px 4px rgba(0,0,0,.35);animation:slide .8s cubic-bezier(.3,1.3,.5,1) both}
@keyframes slide{from{left:50%}}.gt .dot.ok{background:var(--ok)}.gt .dot.low{background:var(--w)}.gt .dot.high{background:var(--bad)}.gn{font-size:.75rem;color:var(--mut)}
.conf{position:fixed;top:-40px;font-size:1.6rem;pointer-events:none;z-index:9;animation:fall 2.4s linear forwards}@keyframes fall{to{transform:translateY(110vh) rotate(360deg)}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.layout{display:grid;grid-template-columns:minmax(300px,400px) minmax(0,1fr);gap:16px;align-items:start}
.layout>.card{margin:0}.two{grid-template-columns:1fr!important}#fields{grid-template-columns:1fr 1fr}
#out{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;align-items:start}
#out .card,#out .mood,#out .note{margin:0}#out .full{grid-column:1/-1}.tip:last-child{margin-bottom:0}
.ph{text-align:center;color:var(--mut);padding:44px 20px}.phi{font-size:3rem;display:inline-block;animation:sway 4s ease-in-out infinite}
@media(max-width:900px){.layout{grid-template-columns:1fr}}
main{padding:10px 16px}.hero{padding:12px 16px 16px;margin:2px 0 10px}.hero h1{font-size:1.2rem;margin:0 0 2px}.hero p{font-size:.85rem}.hero .em{font-size:1.9rem}
.side{position:sticky;top:10px;display:flex;flex-direction:column;max-height:calc(100vh - 20px);padding:12px 14px}
.side .scroll{flex:1;min-height:0;overflow-y:auto;padding-right:2px}
.side .actions{flex:none;display:flex;gap:8px;margin-top:8px;padding-top:10px;border-top:1px solid var(--line)}.side .actions .btn:first-child{flex:1}
.side h2{font-size:.92rem;margin:8px 0 4px}.side .hint{color:var(--mut);margin:6px 0 0;font-size:.8rem}
.crops button{padding:6px 10px}.crops .big{font-size:1.5rem}.two{gap:6px!important;margin-top:2px!important}
#envBox .grid{margin-bottom:6px}#fields{gap:6px}label.f{font-size:.78rem;gap:2px}input,select,textarea{padding:5px 8px}textarea{min-height:44px}
.drop{display:flex;align-items:center;justify-content:center;gap:10px;padding:8px 10px;font-size:.85rem}.drop img{max-height:52px;border-radius:6px}
@media(max-width:900px){.side{position:static;max-height:none}.side .scroll{overflow:visible}.side .actions{position:sticky;bottom:0;background:var(--card);z-index:5;padding-bottom:4px}}
footer{font-size:.8rem;color:var(--mut);margin:16px 0 28px}[hidden]{display:none!important}
</style></head>
<body><main>
<header class="hero"><div class="seg" id="langs"><button data-l="lt">LT</button><button data-l="en">EN</button></div><h1 data-t="app_title"></h1><p data-t="hero_sub"></p><div class="em" aria-hidden="true">🌱🍅🥒</div></header>
<div class="layout"><div class="card side">
 <div class="scroll">
 <div class="crops" id="crops"><button data-c="tomato"><span class="big">🍅</span><b></b></button><button data-c="cucumber"><span class="big">🥒</span><b></b></button></div>
 <p class="hint" data-t="hint_any"></p><div class="two">
 <div id="envBox"><h2 data-t="env_section"></h2><div class="grid"><label class="f"><span data-t="stage_label"></span><select id="stage"></select></label></div><div class="grid" id="fields"></div></div>
 <div id="imgBox"><h2 data-t="img_section"></h2>
  <div class="drop" id="drop" tabindex="0"><span id="dropTxt" data-t="web_drop"></span><img id="prev" hidden alt=""></div>
  <input type="file" id="file" accept="image/*" hidden></div></div>
 <h2 data-t="query_label"></h2><textarea id="q" rows="2"></textarea>
 </div>
 <div class="actions"><button class="btn" id="go"></button> <button class="btn sec" id="reset" data-t="web_reset"></button><button class="btn sec" id="hist" data-t="hist_short"></button></div>
</div>
<div id="out"></div></div>
<footer><div class="note warn">⚠️ <span data-t="disclaimer"></span></div><b data-t="authors_label"></b>: <span id="authors"></span><br>🤖 <span data-t="ai_note"></span><br><small id="modelinfo"></small></footer>
</main>
<script>
const $=s=>document.querySelector(s),E=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const M=['temp_c','humidity_pct','soil_moisture_pct','ph'];
let D,lang='lt',crop='tomato',photo=null,photoData=null,last=null,hist=null,view_='result';
const T=(k,p,l=lang)=>{let s=D.txt[l][k]??D.txt.lt[k]??k;for(const x in p)s=s.replaceAll('{'+x+'}',p[x]);return s},fmt=x=>String(+(+x).toFixed(4)),U=m=>D.units[m];
const api=async(p,b)=>(await fetch(p,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:undefined)).json();
function mood(c){const un=c.vis&&c.vis.flags.some(f=>f==='no_leaf'||f==='too_dark'),pr=c.vis&&!c.vis.err&&!un&&c.vis.label!=='healthy'?1:0,n=(c.env?c.env.d.length:0)+pr,
  lvl=(c.env&&c.env.overall==='critical')||n>=3?'bad':(n>0||un)?'warn':'good';return{lvl,face:{good:'😄',warn:'🤔',bad:'😟'}[lvl]}}
function party(){if(matchMedia('(prefers-reduced-motion:reduce)').matches)return;for(let i=0;i<18;i++){const s=document.createElement('span');s.className='conf';s.textContent=['🍅','🥒','🌱','✨','🍃'][i%5];s.style.left=Math.random()*100+'vw';s.style.animationDelay=Math.random()*.8+'s';document.body.appendChild(s);setTimeout(()=>s.remove(),3500)}}
function adapt(r){const tp=a=>(a||[]).map(t=>({title:()=>t.title[lang],items:t.items})),c={q:r.query||'',intent:{diagnosis:'lead_diagnosis',care_advice:'lead_care'}[r.intent]||'lead_general',id:r.consultation_id,
  F:r.findings.map(f=>()=>f[lang]),A:r.actions,wt:tp(r.tips.water),ft:tp(r.tips.fert),pt:tp(r.tips.prot),pst:tp(r.tips.pest)};
  if(r.env){c.env={overall:r.env.overall,ms:r.env.metrics.map(m=>({m:m.metric,v:m.value,lo:m.lo,hi:m.hi,st:m.status}))};c.env.d=c.env.ms.filter(m=>m.st==='low'||m.st==='high')}
  if(r.vision)c.vis={label:r.vision.label,conf:r.vision.confidence,probs:r.vision.probs,flags:r.vision.flags,err:r.vision.error,overlay:r.overlay};return c}
function render(){const o=$('#out');
  if(view_==='history'){o.innerHTML=`<div class="card full"><h2>📜 ${E(T('history_title'))}</h2>`+(hist&&hist.length?hist.map(h=>`<div class="tip"><b>${E(String(h.created_at).slice(0,16))}</b> · ${E(h.mode)}${h.user_query?' · „'+E(h.user_query)+'“':''}<br><small>${E(String(h.recommendation).slice(0,260))}…</small></div>`).join(''):`<p>${E(T('history_empty'))}</p>`)+'</div>';return}
  if(!last){o.innerHTML=`<div class="card full ph"><div class="phi">🌿</div><p>${E(T('ph_text'))}</p></div>`;return}
  const c=last,md=mood(c);let h=`<div class="mood full ${md.lvl}"><span class="face">${md.face}</span><div>${E(T('mood_'+md.lvl))}<small>${E(T('mood_sub_'+md.lvl))}</small></div></div>`;
  if(c.env){h+=`<div class="card"><h2>🌡️ ${E(T('env_title'))} — <span class="chip ${c.env.overall}">${E(T('ov_'+c.env.overall))}</span></h2>`+c.env.ms.map(m=>{const sp=(m.hi-m.lo)*.6,mn=m.lo-sp,w=m.hi-m.lo+2*sp,cl=x=>Math.max(2,Math.min(98,100*(x-mn)/w));
    return `<div class="g"><div class="gh"><span>${E(T('m_'+m.m))}</span><span class="chip ${m.st}">${m.v===null?'–':E(fmt(m.v)+U(m.m))} · ${E(T('st_'+m.st))}</span></div><div class="gt"><i class="band" style="left:${100*(m.lo-mn)/w}%;width:${100*(m.hi-m.lo)/w}%"></i>${m.v===null?'':`<b class="dot ${m.st}" style="left:${cl(m.v)}%"></b>`}</div><div class="gn">${E(T('col_norm'))}: ${fmt(m.lo)}–${fmt(m.hi)}${E(U(m.m))}</div></div>`}).join('')+'</div>'}
  if(c.vis&&!c.vis.err){h+=`<div class="card"><h2>📷 ${E(T('img_title'))}</h2><div class="vis"><canvas id="c1" width="128" height="128"></canvas><canvas id="c2" width="128" height="128" title="${E(T('overlay_title'))}"></canvas><div style="flex:1;min-width:180px"><b>${E(T('probs_title'))}</b>`+
    Object.entries(c.vis.probs).sort((a,b)=>b[1]-a[1]).slice(0,6).map(([k,v])=>`<div class="bar"><span>${E(D.short[k]?D.short[k][lang]:k)}</span><i style="width:${Math.round(v*100)}%"></i><span>${Math.round(v*100)}%</span></div>`).join('')+'</div></div></div>'}
  h+='<div class="card full"><h2 style="margin-top:0">🩺 '+E(T(c.intent)+(c.q.trim()?' '+T('with_query',{q:c.q.trim()}):''))+'</h2><ul>'+c.F.map(f=>`<li>${E(f())}</li>`).join('')+'</ul>';
  if(c.A.length)h+=`<h3>✅ ${E(T('steps_title'))}</h3><ol>`+c.A.map(a=>`<li>${E(a[lang])}</li>`).join('')+'</ol>';
  h+='</div>';
  [['g_water_title',c.wt,'w'],['g_fert_title',c.ft,''],['g_prot_title',c.pt,'p'],['g_pest_title',c.pst,'k']].forEach(([k,t,cl])=>{if(t.length){h+=`<div class="card"><h3 style="margin-top:0">${{g_water_title:'💧',g_fert_title:'🌿',g_prot_title:'🛡️',g_pest_title:'🐛'}[k]} ${E(T(k))}</h3>`;t.forEach(x=>h+=`<div class="tip ${cl}"><b>${E(x.title())}</b><ul>`+x.items.map(([l,v])=>`<li><b>${E(typeof l==='object'?l[lang]:T(l))}:</b> ${E(v[lang])}</li>`).join('')+'</ul></div>');h+='</div>'}});
  if(c.ft.length||c.pt.length||c.pst.length)h+=`<div class="note info full">ℹ️ ${E(T('guides_caution'))}</div>`;
  if(c.id)h+=`<div class="full" style="font-size:.8rem;color:var(--mut)">${E(T('consult_id'))}: ${c.id}</div>`;
  o.innerHTML=h;
  if(c.vis&&!c.vis.err&&photo&&c.vis.overlay){$('#c1').getContext('2d').drawImage(photo,0,0,128,128);const im=new Image();im.onload=()=>$('#c2').getContext('2d').drawImage(im,0,0,128,128);im.src='data:image/png;base64,'+c.vis.overlay}}
function texts(){document.documentElement.lang=lang;document.querySelectorAll('[data-t]').forEach(e=>e.textContent=T(e.dataset.t));
  M.forEach(m=>$('#lb_'+m).textContent=T('m_'+m)+(U(m).trim()?', '+U(m).trim():''));[...$('#stage').options].forEach(o=>o.textContent=T('stage_'+o.value));
  $('#q').placeholder=T('query_placeholder');$('#go').textContent=T('run_btn');$('#authors').textContent=D.authors;
  document.querySelectorAll('#crops button').forEach(b=>{b.querySelector('b').textContent=T('crop_'+b.dataset.c);b.setAttribute('aria-pressed',b.dataset.c===crop)});
  const mt=D.crops[crop].meta;$('#modelinfo').textContent=(mt.trained_on==='real'?'':T('data_note')+' ')+T('model_line',{src:T(mt.trained_on==='real'?'src_real':'src_synth'),n:mt.n_train,acc:(mt.test_acc*100).toFixed(1).replace('.',lang==='lt'?',':'.')+' %'});
  if(!photo)$('#dropTxt').textContent=T('web_drop')}
function view(){document.querySelectorAll('#langs button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.l===lang));texts();render()}
function setPhoto(src){const i=new Image();i.onload=()=>{photo=i;const k=Math.min(1,1024/Math.max(i.naturalWidth,i.naturalHeight)),c=document.createElement('canvas');c.width=Math.round(i.naturalWidth*k);c.height=Math.round(i.naturalHeight*k);c.getContext('2d').drawImage(i,0,0,c.width,c.height);photoData=c.toDataURL('image/jpeg',.9);$('#prev').src=src;$('#prev').hidden=false;$('#dropTxt').textContent=''};i.src=src}
function setCrop(){const cur=$('#stage').value,st=D.crops[crop].stages;$('#stage').innerHTML=st.map(s=>`<option value="${s}">${s}</option>`).join('');$('#stage').value=st.includes(cur)?cur:(st.includes('zydejimas')?'zydejimas':st[0])}
function showErr(e){last=null;view_='result';$('#out').innerHTML=`<div class="card err full">❌ ${E(e.key?T(e.key,e.kw):(e.text||T('srv_err')))}</div>`}
async function analyze(){const raw=Object.fromEntries(M.map(m=>[m,$('#in_'+m).value])),filled=M.some(m=>raw[m].trim()!=='');
  if(!filled&&!photo)return showErr({key:'err_need_any',kw:{}});
  const b=$('#go');b.disabled=true;b.textContent=T('wait');
  try{const r=await api('/api/analyze',{crop,stage:$('#stage').value,values:raw,query:$('#q').value,lang,image:photo?photoData:null});
    if(r.error)return showErr(r.error);last=adapt(r);view_='result';render();if(innerWidth<900)$('#out').scrollIntoView?.({behavior:'smooth',block:'start'});if(mood(last).lvl==='good')party()}
  catch(e){showErr({text:T('srv_err')})}finally{b.disabled=false;b.textContent=T('run_btn')}}
async function init(){D=await api('/api/init');
  $('#fields').innerHTML=M.map(m=>`<label class="f"><span id="lb_${m}"></span><input id="in_${m}" inputmode="decimal" autocomplete="off"></label>`).join('');setCrop();
  document.querySelectorAll('#crops button').forEach(b=>b.onclick=()=>{crop=b.dataset.c;last=null;view_='result';setCrop();view()});
  document.querySelectorAll('#langs button').forEach(b=>b.onclick=()=>{lang=b.dataset.l;view()});
  const rd=f=>{if(f){const r=new FileReader();r.onload=()=>setPhoto(r.result);r.readAsDataURL(f)}},dr=$('#drop');
  dr.onclick=()=>$('#file').click();$('#file').onchange=e=>rd(e.target.files[0]);dr.ondragover=e=>{e.preventDefault();dr.classList.add('over')};dr.ondragleave=()=>dr.classList.remove('over');dr.ondrop=e=>{e.preventDefault();dr.classList.remove('over');rd(e.dataTransfer.files[0])};
  $('#reset').onclick=()=>{M.forEach(m=>$('#in_'+m).value='');$('#q').value='';photo=photoData=null;last=null;view_='result';$('#prev').hidden=true;$('#file').value='';view()};
  $('#hist').onclick=async()=>{hist=await api('/api/history?crop='+crop);view_='history';render()};$('#go').onclick=analyze;view()}
init();
</script></body></html>
'''

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/": self._send(200, UI_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif u.path == "/api/init": self._send(200, jdump(init_payload()))
        elif u.path == "/api/history":
            S = systems.get(parse_qs(u.query).get("crop", ["tomato"])[0], systems["tomato"])
            df = S.recent_consultations(12); self._send(200, jdump(df.to_dict("records") if len(df) else []))
        else: self._send(404, b"{}")
    def do_POST(self):
        if urlparse(self.path).path != "/api/analyze": return self._send(404, b"{}")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")); res = analyze(req)
        except Exception as e:
            import traceback; traceback.print_exc(); res = {"error": {"text": f"{type(e).__name__}: {e}"}}
        self._send(200, jdump(res))
    def log_message(self, *a): pass

def main():
    for port in range(PORT, PORT + 15):
        try: srv = ThreadingHTTPServer(("127.0.0.1", port), Handler); break
        except OSError: continue
    else: sys.exit("Nepavyko rasti laisvo prievado.")
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"\n✔ Programa veikia: {url}   (sustabdyti: Ctrl+C)")
    for c, S in systems.items(): print(f"  {c}: modelis apmokytas su {S.vision_eval.meta.get('trained_on')} duomenimis, klasių: {len(S.vision_eval.classes)}")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: print("\nProgramos darbas baigtas.")

if __name__ == "__main__":
    main()
