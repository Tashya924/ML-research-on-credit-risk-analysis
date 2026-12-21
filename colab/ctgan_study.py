# =====================================================================================
# ONE-CELL COLAB SCRIPT (T4 GPU runtime): why does CTGAN get worse as more rows are added?
# Paste into ONE Colab cell and run. Runtime > Change runtime type > T4 GPU.
#
# Hypotheses tested (same 5 splits, same classifiers and cutoff rule as the main study):
#   H1 class prior: CTGAN rows added in the natural class mix (about 78% no default) shift the
#      training set toward "no default", so probabilities shrink and the 0.5 cutoff fails.
#      Test: natural-mix sets of growing size, scored at cutoff 0.5 and at the validation cutoff,
#      and with cutoff-free metrics (AP, ROC-AUC). If only F1@0.5 and recall@0.5 fall, it is the prior.
#   H2 fidelity/training: CTGAN rows are poor defaulters (20 epochs, wrong joint distribution).
#      Test: balanced 1:1 sets (the same protocol as diffusion and AGSS) from a CTGAN trained on all rows
#      (conditioned on default=1) and from a CTGAN trained on defaulters only, with 20, 100 and 300 epochs.
#      If AP/ROC-AUC fall or stay below original data even when balanced, it is generator quality.
# Output: tables printed and a zip downloaded. Progress lines every 30 s.
# =====================================================================================
import os, sys, time, json, shutil, subprocess, threading, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore")

SEEDS = [101, 202, 303, 404, 505]
EPOCHS = [20, 100, 300]                 # CTGAN training epochs (round 1 used 20)
NATURAL_SIZES = [10_000, 50_000, 100_000, 250_000]   # rows added in the natural class mix (E=20 model)
WORKERS = None                          # parallel seeds; None = auto (2-3)
HEARTBEAT_SECONDS = 30
REPO_URL = "https://github.com/Tashya924/ML-research-on-credit-risk-analysis.git"
FAST = os.environ.get("CR_FAST") == "1"  # local smoke test
if FAST: SEEDS, EPOCHS, NATURAL_SIZES = SEEDS[:2], [1], [2000]
import torch
USE_DRIVE = True                         # save results to Google Drive so a disconnect does not lose them; reruns resume
if not torch.cuda.is_available() and not FAST:
    print("!! No GPU found: using the CPU preset (3 seeds, 20 and 100 epochs, sizes up to 100k). Expect hours, not minutes.", flush=True)
    SEEDS, EPOCHS, NATURAL_SIZES = SEEDS[:3], [20, 100], [10_000, 50_000, 100_000]

_out = os.environ.get("CR_OUT", "/content/ctgan_study")
if USE_DRIVE and "CR_OUT" not in os.environ:
    try:
        from google.colab import drive; drive.mount("/content/drive"); _out = "/content/drive/MyDrive/ctgan_study"
    except Exception as e: print("Drive not mounted, saving locally:", e)
OUT = Path(_out); OUT.mkdir(parents=True, exist_ok=True)
print("Results folder:", OUT, "(rerun the cell after a disconnect: finished training sets are skipped)", flush=True)
REPO = Path(os.environ.get("CR_REPO", "/content/repo"))
def sh(c, **k): return subprocess.run(c, check=True, **k)
print("STEP 1: repository and packages ...", flush=True)
if not REPO.exists():
    sh(["git", "clone", "-q", REPO_URL, str(REPO)], env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
sh([sys.executable, "-m", "pip", "install", "-q", "ctgan", "-r", str(REPO / "requirements.txt")])
import numpy as np, pandas as pd

WORKER = r'''
import sys, json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
sys.path.insert(0, ".")
from scipy.stats import ks_2samp
from ctgan import CTGAN
from creditrisk.data import TARGET, CAT, load_dataset, partitions, classifier_preprocessor
from creditrisk.classifiers import make_models
from creditrisk.metrics import metrics, threshold
seed, out, epochs_list, sizes = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]), json.loads(sys.argv[4])
cuda = torch.cuda.is_available()
def say(m): print(time.strftime("%H:%M:%S"), f"seed {seed}: {m}", flush=True)
ds = load_dataset(); (train, val, test), _ = partitions(ds.frame, seed)
feats = [c for c in train.columns if c != TARGET]; num = [c for c in feats if c not in CAT]
pre = classifier_preprocessor(train[feats], list(ds.categorical)).fit(train[feats])
Xtr, ytr = pre.transform(train[feats]), train[TARGET].to_numpy()
Xva, yva = pre.transform(val[feats]), val[TARGET].to_numpy(); Xte, yte = pre.transform(test[feats]), test[TARGET].to_numpy()
needed = int((ytr == 0).sum() - (ytr == 1).sum()); real_def = train[train[TARGET] == 1]
lo, hi = train[num].min(), train[num].max()
import os
_csv = f"{out}/seed_{seed}.csv"
rows = pd.read_csv(_csv).to_dict("records") if os.path.exists(_csv) else []
done = {r["variant"] for r in rows}
def need(*labels): return any(l not in done for l in labels)

def fit(df, discrete, epochs):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CTGAN(epochs=epochs, batch_size=500, verbose=False, cuda=cuda); t = time.time(); m.fit(df, discrete)
    return m, time.time() - t

def clean(g):
    g = g.copy(); g[num] = g[num].clip(lo, hi, axis=1); return g

def evaluate(label, gen, epochs, kind, fit_s, share=None):
    if label in done: return
    done.add(label); gen = clean(gen); gd = gen[gen[TARGET] == 1]
    ks = float(np.median([ks_2samp(real_def[c], gd[c]).statistic for c in num])) if len(gd) > 20 else float("nan")
    X = np.concatenate([Xtr, pre.transform(gen[feats])]) if len(gen) else Xtr; y = np.r_[ytr, gen[TARGET].to_numpy().astype(int)]
    for name, model in make_models(seed, 1).items():
        t = time.time(); model.fit(X, y); pv = model.predict_proba(Xva)[:, 1]; pt = model.predict_proba(Xte)[:, 1]; cut = threshold(yva, pv)
        for policy, c in (("raw_0.5", 0.5), ("validation_f1", cut)):
            rows.append(dict(seed=seed, variant=label, kind=kind, epochs=epochs, added_rows=len(gen), generated_default_share=(share if share is not None else (float(gen[TARGET].mean()) if len(gen) else float("nan"))),
                             train_default_share=float(y.mean()), ks_median_defaulters=ks, ctgan_fit_seconds=fit_s, model=name, policy=policy, threshold=c, **metrics(yte, pt, c)))
        say(f"{label} / {name}: fit {time.time() - t:.0f} s")
    pd.DataFrame(rows).to_csv(f"{out}/seed_{seed}.csv", index=False)

# reference without any synthetic rows
evaluate("real_only", train.iloc[0:0], 0, "reference", 0.0)
nat_small = lambda E: [f"all_rows_E{E}_natural_{n // 1000}k" for n in sizes] if E == epochs_list[0] else ([f"all_rows_E{E}_natural_{sizes[min(2, len(sizes) - 1)] // 1000}k"] if E == epochs_list[-1] else [])
for E in epochs_list:
    nat = nat_small(E); lab_bal = f"all_rows_E{E}_balanced"; lab_def = f"defaulters_only_E{E}_balanced"
    if need(lab_bal, *nat):
        say(f"training CTGAN on all rows, {E} epochs"); full, fs = fit(train, list(CAT) + [TARGET], E); say(f"  done in {fs:.0f} s")
        g = full.sample(needed, condition_column=TARGET, condition_value=1)
        share = float(g[TARGET].mean()); g[TARGET] = 1   # label forced to 1 as in the main study; share = how often the condition was honoured
        evaluate(lab_bal, g, E, "balanced", fs, share)
        for lab in nat:
            n = int(lab.rsplit("_", 1)[1][:-1]) * 1000
            evaluate(lab, full.sample(n), E, "natural_mix", fs)
    else:
        say(f"all-rows sets for {E} epochs already done")
    if need(lab_def):
        say(f"training CTGAN on defaulters only, {E} epochs"); dm, fs2 = fit(real_def[feats], list(CAT), E); say(f"  done in {fs2:.0f} s")
        g2 = dm.sample(needed); g2[TARGET] = 1
        evaluate(lab_def, g2, E, "balanced", fs2)
    else:
        say(f"defaulter-only set for {E} epochs already done")
say("finished")
'''
(OUT / "worker.py").write_text(WORKER)
wdir = OUT / "seeds"; wdir.mkdir(exist_ok=True)
workers = WORKERS or min(max((os.cpu_count() or 2), 2), 3)
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
print(f"STEP 2: training and evaluating, {len(SEEDS)} seeds, {workers} at a time. A status line (heart) prints every {HEARTBEAT_SECONDS} s.", flush=True)
t0 = time.time(); stop = threading.Event(); finished = []

def run(seed):
    log = open(wdir / f"seed_{seed}.log", "w")
    r = subprocess.run([sys.executable, str(OUT / "worker.py"), str(seed), str(wdir), json.dumps(EPOCHS), json.dumps(NATURAL_SIZES)], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    finished.append((seed, r.returncode)); print(f"  seed {seed} {'done' if r.returncode == 0 else 'FAILED, see ' + str(wdir / f'seed_{seed}.log')} after {(time.time() - t0) / 60:.1f} min", flush=True)

def beat():
    while not stop.wait(float(os.environ.get("CR_HEARTBEAT", HEARTBEAT_SECONDS))):
        sets = 0; lines = []
        for sd in SEEDS:
            f = wdir / f"seed_{sd}.csv"; lg = wdir / f"seed_{sd}.log"
            if f.exists(): sets += pd.read_csv(f).variant.nunique()
            if lg.exists() and sd not in [s for s, _ in finished]:
                t = lg.read_text().strip().splitlines(); lines.append(t[-1][:150] if t else "starting")
        total = len(SEEDS) * (1 + len(EPOCHS) * 2 + len(NATURAL_SIZES) + 1)
        el = time.time() - t0; eta = f"{el / max(sets, 1) * (total - sets) / 60:.0f} min" if sets else "?"
        gpu = ""
        try:
            u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
            gpu = f" | GPU {u.split(',')[0].strip()}% util" if u else ""
        except Exception: pass
        print(f"  ♥ {time.strftime('%H:%M:%S')} training sets evaluated {sets}/{total} | elapsed {el / 60:.1f} min | ETA ~{eta}{gpu}", flush=True)
        for l in lines: print("       ", l, flush=True)
threading.Thread(target=beat, daemon=True).start()
with ThreadPoolExecutor(workers) as ex: list(ex.map(run, SEEDS))
stop.set()

# ---------------------------------------------------------------- summaries
frames = [pd.read_csv(f) for f in sorted(wdir.glob("seed_*.csv"))]
if not frames: sys.exit("No results produced; check seed logs in " + str(wdir))
m = pd.concat(frames, ignore_index=True)
ref = []   # reference generators from the main study (same splits and classifiers)
for sd in SEEDS:
    for meth in ("real", "diffusion_mlp", "diffusion_transformer", "agss_interpolation", "agss_diffusion_mlp", "agss_diffusion_transformer"):
        p = REPO / "results" / "credit_card" / f"seed_{sd}" / meth / "metrics.csv"
        if p.exists():
            r = pd.read_csv(p); r["variant"] = "[main study] " + meth; r["kind"] = "reference"; r["epochs"] = np.nan; r["added_rows"] = r.synthetic_rows; ref.append(r)
if ref and not FAST: m = pd.concat([m, pd.concat(ref, ignore_index=True)], ignore_index=True)
m.to_csv(OUT / "all_metrics.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
def show(title, df, name):
    print("\n" + "=" * 110 + f"\n{title}\n" + "=" * 110); print(df.to_string(index=False)); df.to_csv(OUT / f"{name}.csv", index=False)
v = m[m.policy == "validation_f1"]; r05 = m[m.policy == "raw_0.5"]
agg = v.groupby("variant").agg(kind=("kind", "first"), epochs=("epochs", "first"), added_rows=("added_rows", "mean"),
        gen_default_share=("generated_default_share", "mean"), ks_defaulters=("ks_median_defaulters", "mean"),
        AP=("average_precision", "mean"), AP_sd=("average_precision", "std"), ROC_AUC=("roc_auc", "mean"), F1_valcut=("f1", "mean")).reset_index()
a5 = r05.groupby("variant").agg(F1_at_0_5=("f1", "mean"), recall_at_0_5=("recall", "mean"), precision_at_0_5=("precision", "mean")).reset_index()
tab = agg.merge(a5, on="variant").sort_values(["kind", "added_rows", "variant"]).round(4)
show("A. Mean over 5 splits and 4 classifiers (AP, ROC-AUC and F1_valcut use the validation cutoff; *_at_0_5 use cutoff 0.5)", tab, "summary_by_variant")
real = v[v.variant == "real_only"].set_index(["seed", "model"]).average_precision
pv = v[v.variant != "real_only"].copy(); pv["d_AP"] = pv.apply(lambda r: r.average_precision - real.get((r.seed, r.model), np.nan), axis=1)
pd_ = pv.groupby("variant").agg(d_AP_mean=("d_AP", "mean"), d_AP_sd=("d_AP", "std")).round(4).reset_index()
show("B. Paired AP difference to original data only (same split and classifier; negative = worse than no synthetic rows)", pd_, "paired_ap")
show("C. Mean AP by classifier", v.pivot_table(index="variant", columns="model", values="average_precision").round(4).reset_index(), "ap_by_classifier")
nat = tab[tab.kind == "natural_mix"]
print("\nREAD-OUT\n  Natural-mix rows: if F1_at_0_5 and recall_at_0_5 fall with size while AP and ROC_AUC stay flat, the loss is the class-prior shift (H1).\n  Balanced rows: if AP stays below real_only, CTGAN rows are poorer defaulters than the originals (H2); compare epochs 20/100/300 and the KS column (lower = closer to real defaulters).")
arch = shutil.make_archive(str(OUT), "zip", OUT); print("\nSaved", arch, f"| total {(time.time() - t0) / 60:.1f} min")
try:
    from google.colab import files; files.download(arch)
except Exception: pass
