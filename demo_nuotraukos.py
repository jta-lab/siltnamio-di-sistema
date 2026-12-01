"""Iš TESTAVIMO aibės (vaizdai, kurių modelis mokymo metu nematė) išrenka teisingai ir užtikrintai atpažintas nuotraukas demonstracijai.
Paleidimas (Anaconda Prompt, tame pačiame aplanke kaip programa.py):   python demo_nuotraukos.py
Rezultatas: aplankas demo_nuotraukos/<augalas>/<klasė>/ – šias nuotraukas įkelkite į programą demonstracijos metu.
Pristatydami sakykite aiškiai, kad tai testavimo aibės nuotraukos iš duomenų rinkinio."""
import io, json, os, shutil, sys, contextlib
os.environ.setdefault("MPLBACKEND", "Agg")
from pathlib import Path
HERE = Path(__file__).resolve().parent; os.chdir(HERE)
NB = HERE / "Pomidoru_siltnamio_DI_sistema.ipynb"; PER_CLASS = 3
if not NB.exists(): sys.exit("Nerastas Pomidoru_siltnamio_DI_sistema.ipynb šiame aplanke.")
G = {"__name__": "demo"}
with contextlib.redirect_stdout(io.StringIO()):                      # ta pati duomenų ir savybių logika kaip mokant
    for c in json.load(open(NB, encoding="utf-8"))["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.lstrip().startswith(("# ── 0.", "# ── 1.", "# ── 2.", "# ── 3.", "# ── 4.")): exec(compile(s, "<nb>", "exec"), G)
import numpy as np, joblib
from sklearn.model_selection import train_test_split
out_dir = HERE / "demo_nuotraukos"; shutil.rmtree(out_dir, ignore_errors=True); lines = []
for crop, items, model_path in (("pomidorai", G["ITEMS"], "models/leaf_classifier.joblib"), ("agurkai", G["ITEMS_C"], "models/cucumber_leaf_classifier.joblib")):
    bundle = joblib.load(model_path); model = bundle["model"]; y = np.array([l for _, l in items])
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=G["SEED"])
    if len(idx_tr) != bundle.get("n_train"):
        print(f"⚠ {crop}: dabartinis rinkinys ({len(idx_tr)} mokymui) nesutampa su modelio mokymu ({bundle.get('n_train')}). Rinkinys keistas po mokymo – paleiskite iš naujo: python paleisti_notebooka.py"); continue
    X = np.vstack([G["extract_features"](G["load_rgb"](items[i][0])) for i in idx_te]); P = model.predict_proba(X); cls = list(model.classes_)
    print(f"\n{crop}: testavimo vaizdų {len(idx_te)}, tikslumas šioje aibėje {np.mean([cls[p.argmax()] == y[i] for p, i in zip(P, idx_te)]):.1%}")
    for lab in cls:
        cand = sorted([(P[k].max(), items[i][0]) for k, i in enumerate(idx_te) if y[i] == lab and cls[P[k].argmax()] == lab], reverse=True)[:PER_CLASS]
        d = out_dir / crop / str(lab); d.mkdir(parents=True, exist_ok=True)
        for conf, src in cand:
            dst = d / f"{conf:.0%}_{src.name}".replace("%", "proc"); shutil.copy2(src, dst); lines.append(f"{crop}/{lab}: {dst.name} (modelio patikimumas {conf:.0%})")
        print(f"  {lab:14s} -> {len(cand)} nuotraukos, patikimumas {', '.join(f'{c:.0%}' for c, _ in cand)}")
(out_dir / "SARASAS.txt").write_text("Šios nuotraukos yra iš TESTAVIMO aibės (mokymo metu nenaudotos).\n\n" + "\n".join(lines), encoding="utf-8")
print(f"\n✔ Nuotraukos išsaugotos: {out_dir}")
