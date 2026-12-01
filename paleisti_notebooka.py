"""Paleidžia notebook'o kodą kaip paprastą Python programą (be Jupyter ir be „kernel“).
   Paleidimas (Anaconda Prompt, aplanke, kuriame yra notebook'as ir data/):
       python paleisti_notebooka.py                                   -> pagrindinė programa (mokymas ir eksperimentai)
       python paleisti_notebooka.py Pomidoru_sistemos_testavimas.ipynb -> testavimo notebook'as
   Grafikai išsaugomi aplanke results/figs_run, visa tekstinė išvestis – results/paleidimo_isvestis.txt"""
import os, sys, json, time, traceback
os.environ["MPLBACKEND"] = "Agg"
from pathlib import Path
nb_path = Path(sys.argv[1] if len(sys.argv) > 1 else "Pomidoru_siltnamio_DI_sistema.ipynb")
Path("results/figs_run").mkdir(parents=True, exist_ok=True)
class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x): [f.write(x) or f.flush() for f in self.s]
    def flush(self): [f.flush() for f in self.s]
log = open("results/paleidimo_isvestis.txt", "w", encoding="utf-8"); sys.stdout = Tee(sys.__stdout__, log)
import matplotlib.pyplot as plt
fig_n = [0]
def save_show(*a, **k):
    for num in plt.get_fignums():
        fig_n[0] += 1; plt.figure(num).savefig(f"results/figs_run/fig_{fig_n[0]:02d}.png", dpi=110, bbox_inches="tight")
    plt.close("all")
plt.show = save_show
import pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 60)
nb = json.load(open(nb_path, encoding="utf-8")); G = {"__name__": "__main__"}; t0 = time.time()
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
for i, c in enumerate(cells):
    src = "".join(c["source"])
    if src.lstrip().startswith(("# ── 8", "# ── 7")) and "main" not in nb_path.name.lower() and False: continue
    if src.lstrip().startswith("# ── 8"): print(f"[{i}] sąsajos ląstelė praleista"); continue      # grafinė sąsaja be Jupyter nereikalinga
    print(f"\n===== ląstelė {i + 1}/{len(cells)} | praėjo {time.time() - t0:.0f} s =====")
    try: exec(compile(src, f"<ląstelė {i}>", "exec"), G)
    except Exception: traceback.print_exc(); print(f"\n✘ Klaida ląstelėje {i}. Atsiųskite man visą šią išvestį."); break
else: print(f"\n✔ Baigta per {time.time() - t0:.0f} s. Rezultatai: results/paleidimo_isvestis.txt, grafikai: results/figs_run/")
