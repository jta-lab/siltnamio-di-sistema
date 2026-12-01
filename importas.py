"""Vaizdų archyvo importas į programą (be Jupyter). Paleidimas (Anaconda Prompt):
   python importas.py "C:\\kelias\\iki\\aplanko" --augalas tomato            -> parodo planą
   python importas.py "C:\\kelias\\iki\\aplanko" --augalas tomato --kopijuoti -> nukopijuoja vaizdus į data/"""
import argparse, random, re, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("archyvas", nargs="?", default=r"C:\Users\User\Desktop\III semestras\DI\nuotraukos\pomidorai")
ap.add_argument("--augalas", choices=["tomato", "cucumber"], default=None, help="jei aplankų pavadinimuose augalas nenurodytas")
ap.add_argument("--maks", type=int, default=600, help="daugiausia vaizdų vienai klasei (0 = visi)")
ap.add_argument("--priskirti", nargs="*", default=[], help="aplankas=klasė, pvz.: alternaria_d=early_blight TU=spider_mites")
ap.add_argument("--neimti", nargs="*", default=[], help="papildomi žodžiai, kuriuos turintys keliai praleidžiami, pvz.: fruit train")
ap.add_argument("--nededuplikuoti", action="store_true", help="išjungia beveik identiškų vaizdų (kopijų, pasuktų / atspindėtų) šalinimą")
ap.add_argument("--dup-dist", type=float, default=3.0, help="kopijomis laikomi vaizdai, kurių vidutinis pikselių skirtumas (0–255) mažesnis už šią reikšmę; mažiau = švelniau, 0 = išjungta")
ap.add_argument("--kopijuoti", action="store_true", help="be šio parametro tik parodo planą")
args = ap.parse_args()
ARCHIVE_DIR, DEFAULT_CROP, MAX_PER_CLASS, DRY_RUN = Path(args.archyvas), args.augalas, args.maks, not args.kopijuoti

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
EXCLUDE_WORDS = ("grayscale", "segmented", "augment", "fruit") + tuple(w.lower() for w in args.neimti)   # kopijos ir vaisių nuotraukos (programa vertina lapus) – praleidžiamos
EXTRA = {k.lower(): v for k, v in (x.split("=", 1) for x in args.priskirti)}      # rankiniai priskyrimai: aplankas -> klasė
OUT = {"tomato": Path("data/tomato_leaves"), "cucumber": Path("data/cucumber_leaves")}
CROP_WORDS = {"tomato": ("tomato", "pomidor"), "cucumber": ("cucumber", "agurk")}
print("Darbo aplankas (čia atsiras data/):", Path.cwd().resolve()); print("Archyvas:", ARCHIVE_DIR); print("Režimas:", "PLANAS (nieko nekopijuoja)" if DRY_RUN else "KOPIJAVIMAS", "\n")

def norm_label(name):
    if name.lower() in EXTRA: return EXTRA[name.lower()]
    n = re.sub(r"[^a-z0-9]+", "_", name.lower())
    if "healthy" in n or ("fresh" in n and "leaf" in n): return "healthy"
    if "alternaria" in n and "mite" in n: return None             # neaiški klasė – praleidžiama (pasirinkimui naudokite --priskirti)
    if "aphid" in n: return "aphids"
    if "mite" in n: return "spider_mites"
    if "thrip" in n: return "thrips"
    if "whitefl" in n or "white_fl" in n: return "whitefly"
    if "powdery" in n: return "powdery_mildew"
    if "downy" in n: return "downy_mildew"
    if "early" in n: return "early_blight"
    if "late" in n: return "late_blight"
    if "mold" in n: return "leaf_mold"
    if "chloros" in n or "deficien" in n: return "chlorosis"
    return None

def detect_crop(rel):
    t = str(rel).lower()
    for crop, words in CROP_WORDS.items():
        if any(w in t for w in words): return crop
    return DEFAULT_CROP

if not ARCHIVE_DIR.exists(): raise SystemExit(f"Aplanko nėra: {ARCHIVE_DIR}")
rows, excluded = {}, 0
for p in ARCHIVE_DIR.rglob("*"):
    if p.is_file() and p.suffix.lower() in EXTS:
        rel = p.relative_to(ARCHIVE_DIR)
        if any(w in str(rel).lower() for w in EXCLUDE_WORDS): excluded += 1; continue
        flat = p.parent == ARCHIVE_DIR            # vaizdai be klasių aplankų – klasę bandome atspėti iš failo vardo
        label, source = (norm_label(p.stem), "(pagal failo vardą)") if flat else (norm_label(p.parent.name), p.parent.name)
        rows.setdefault((source, detect_crop(rel), label), []).append(p)
summary = pd.DataFrame([{"aplankas": k[0], "augalas": k[1] or "?", "klasė": k[2] or "—", "vaizdų": len(v), "būsena": "bus importuota" if k[1] and k[2] else "praleista",
                         "pvz. failas": v[0].name[:30], "įtartinų kopijų": sum(bool(re.search(r"(aug|copy|flip|_rot)", q.name.lower())) for q in v)}
                        for k, v in sorted(rows.items(), key=lambda x: str(x[0]))])
if summary.empty: raise SystemExit("Vaizdų nerasta (tikrinami .jpg, .jpeg, .png, .webp).")
print(summary.to_string(index=False)); ok = summary[summary["būsena"] == "bus importuota"]
print(f"\nPraleista kaip kopijų: {excluded} | rasta vaizdų: {summary['vaizdų'].sum()} | bus importuota: {ok['vaizdų'].sum()} (iki {MAX_PER_CLASS or 'visų'} kiekvienai klasei)")
if ok.empty:
    print("\n--- DIAGNOSTIKA (atsiųskite šią išvestį) ---")
    top = sorted(ARCHIVE_DIR.iterdir()); print("Aplanko turinys:", [x.name + ("/" if x.is_dir() else "") for x in top[:30]], "... iš viso", len(top))
    imgs = [q for q in ARCHIVE_DIR.rglob("*") if q.is_file() and q.suffix.lower() in EXTS]; print("Pirmi 15 vaizdų failų:", [str(q.relative_to(ARCHIVE_DIR)) for q in imgs[:15]])
    print("Galimi žymų failai:", [str(q.relative_to(ARCHIVE_DIR)) for q in ARCHIVE_DIR.rglob("*") if q.is_file() and q.suffix.lower() in (".csv", ".json", ".txt", ".xml", ".xlsx")][:10] or "nerasta")
    raise SystemExit(1)
if (summary["augalas"] == "?").any(): print("⚠ Dalyje aplankų augalas neatpažintas – paleiskite su --augalas tomato (arba cucumber).")

def variants(path):
    """Vaizdas sumažintas iki 32×32 pilkų tonų; grąžina 8 variantus (4 pasukimai × atspindys) – tos pačios nuotraukos kopijoms atpažinti."""
    try:
        with Image.open(path) as im:
            im.draft("L", (160, 160)); g = np.asarray(im.convert("L").resize((32, 32), Image.BOX), dtype=np.float32)
    except Exception:
        return None
    return np.stack([x.ravel() for k in range(4) for x in (np.rot90(g, k), np.fliplr(np.rot90(g, k)))])      # 8 × 1024

DUP_DIST = args.dup_dist      # vidutinis pikselių skirtumas (0–255), žemiau kurio vaizdai laikomi tos pačios nuotraukos kopijomis

plan = {}
for (src, crop, label), files in rows.items():
    if crop and label: plan.setdefault((crop, label), []).extend(files)
rnd = random.Random(42)
dups = {}
for k, files in plan.items():
    rnd.shuffle(files)
    if DRY_RUN or args.nededuplikuoti:
        if MAX_PER_CLASS: plan[k] = files[:MAX_PER_CLASS]
    else:                                                    # renkame unikalius vaizdus (be pasikartojančių / pasuktų / atspindėtų)
        kept, kh, dups[k] = [], np.zeros((0, 1024), dtype=np.float32), 0
        for f in files:
            v = variants(f)
            if v is None: continue
            if DUP_DIST > 0 and len(kh) and np.abs(kh[:, None, :] - v[None, :, :]).mean(2).min() < DUP_DIST: dups[k] += 1; continue
            kept.append(f); kh = np.vstack([kh, v[:1]])
            if MAX_PER_CLASS and len(kept) >= MAX_PER_CLASS: break
        plan[k] = kept
        print(f"  {k[0]}/{k[1]}: paimta {len(kept)} unikalių, praleista panašių: {dups[k]}")
print({f"{c}/{l}": len(f) for (c, l), f in plan.items()})
if DRY_RUN:
    print("\n(Plane panašių vaizdų šalinimas nerodomas – jis atliekamas kopijuojant.)")
    print("\nNieko nenukopijuota. Peržiūrėję lentelę, paleiskite dar kartą su --kopijuoti")
else:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for crop in {c for c, _ in plan}:                         # senus (sintetinius) vaizdus perkeliame į atsargą
        if OUT[crop].exists():
            backup = Path("data/_sintetiniai_atsargai") / f"{crop}_{stamp}"; backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(OUT[crop]), str(backup)); print("Seni vaizdai perkelti į", backup)
    for (crop, label), files in plan.items():
        folder = OUT[crop] / label; folder.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(files): shutil.copy2(src, folder / f"real_{i:05d}{src.suffix.lower()}")
    print("\n✔ Importuota į:", Path.cwd().resolve() / "data")
    for crop in OUT:
        if OUT[crop].exists(): print(crop, {d.name: len(list(d.iterdir())) for d in sorted(OUT[crop].iterdir()) if d.is_dir()})
