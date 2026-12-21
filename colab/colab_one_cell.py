# =====================================================================================
# ONE-CELL COLAB SCRIPT for a T4 GPU. Paste this whole file into ONE Colab cell and run it.
# Runtime > Change runtime type > T4 GPU. Nothing else to upload: it clones the public repo.
#
# What it produces (printed, saved under /content/results_bundle, zipped and downloaded):
#   neural_base/    The 16 Nov neural run again (MLP + Transformer x 6 training sets x 5 splits),
#                   this time keeping every per-split score -> mean, SD, paired differences, wins.
#   neural_tuning/  Learning-rate x batch-size grid for both classifiers (split 101), winner chosen by
#                   VALIDATION AP, then the winner is re-run on the other 4 splits and compared with
#                   the default recipe on all 5 splits.
#   (paper_protocol, second_dataset: already run locally; add them to SECTIONS only if you want a re-run.)
#
# Speed: the neural jobs are small and CPU/launch-bound, so one process cannot fill a T4. The cell runs
# several independent jobs at once (one process each, 1 CPU thread each, one shared GPU). Transformer
# jobs (GPU-heavy) and MLP jobs (CPU-heavy) are interleaved so both resources stay busy.
# Worker count = number of CPU cores (min 2, max 4); change WORKERS to override.
# =====================================================================================
SECTIONS = ["neural_base", "neural_tuning"]   # optional extras: "paper_protocol", "second_dataset"
TUNING_SEED = 101                              # split used to tune (selection uses validation AP only)
TUNING_LRS = [3e-4, 1e-3, 3e-3]
TUNING_BATCH_SIZES = [256, 512, 1024]
BASE_SEEDS = [101, 202, 303, 404, 505]
RERUN_WINNER_ON_OTHER_SPLITS = True
WORKERS = None                                 # None = auto
HEARTBEAT_SECONDS = 30                         # a status line is printed this often, so you can see it is alive
REPO_URL = "https://github.com/Tashya924/ML-research-on-credit-risk-analysis.git"

import os, sys, json, glob, shutil, subprocess, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
IN_COLAB = "google.colab" in sys.modules
OUT = Path(os.environ.get("CR_OUT", "/content/results_bundle"))
REPO = Path(os.environ.get("CR_REPO", "/content/repo"))
SECTIONS = os.environ.get("CR_SECTIONS", ",".join(SECTIONS)).split(",")
OUT.mkdir(parents=True, exist_ok=True)


def sh(cmd, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


print("STEP 1: getting the repository (data and code), about 30 s ...", flush=True)
if not REPO.exists():
    sh(f"git clone -q {REPO_URL} {REPO}")
print("STEP 2: installing helper packages ...", flush=True)
sh([sys.executable, "-m", "pip", "install", "-q", "imbalanced-learn", "lightgbm"])
print("setup done", flush=True)

import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, average_precision_score,
                             roc_auc_score, precision_recall_curve, auc)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier,
                              ExtraTreesClassifier, HistGradientBoostingClassifier)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from imblearn.over_sampling import RandomOverSampler, SMOTE
try:
    import lightgbm as lgb
except Exception:
    lgb = None

CSV = REPO / "UCI_Credit_Card.csv"


def show(title, df, name, folder):
    (OUT / folder).mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / folder / f"{name}.csv", index=False)
    print(f"\n===== {title} ({folder}/{name}.csv) =====")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# ------------------------------------------------------------------ 1. paper protocol test
PAPER = {  # Table 2 of Xu et al. (2024): recall, F1, accuracy, precision, PR-AUC
    "Gradient Boosting": (.82, .80, .82, .81, .66), "Random Forest": (.82, .80, .82, .81, .66),
    "Decision Tree": (.81, .80, .81, .80, .66), "AdaBoost": (.82, .79, .82, .81, .64),
    "LDA": (.81, .78, .81, .80, .61), "Logistic Regression": (.78, .68, .78, .61, .50),
    "KNN": (.75, .71, .75, .70, .54), "MLP Classifier": (.74, .73, .74, .72, .59),
    "Gaussian Naive Bayes": (.39, .39, .39, .74, .56), "LightGBM": (.79, .78, .79, .77, .63)}


def table2_models(tuned, rs=42):
    if tuned:  # settings chosen earlier so that protocol P0 reproduces the paper
        m = {"Gradient Boosting": GradientBoostingClassifier(random_state=rs),
             "Random Forest": RandomForestClassifier(random_state=rs, max_depth=12, n_jobs=-1),
             "Decision Tree": DecisionTreeClassifier(random_state=rs, max_depth=8),
             "AdaBoost": AdaBoostClassifier(random_state=rs), "LDA": LinearDiscriminantAnalysis(),
             "Logistic Regression": LogisticRegression(random_state=rs, max_iter=1000, C=0.0001),
             "KNN": KNeighborsClassifier(n_neighbors=5),
             "MLP Classifier": MLPClassifier(hidden_layer_sizes=(50,), random_state=rs, max_iter=200),
             "Gaussian Naive Bayes": GaussianNB()}
        if lgb: m["LightGBM"] = lgb.LGBMClassifier(random_state=rs, max_depth=3, num_leaves=8, learning_rate=0.02, verbose=-1, n_jobs=-1)
    else:      # library defaults, no tuning toward the paper
        m = {"Gradient Boosting": GradientBoostingClassifier(random_state=rs),
             "Random Forest": RandomForestClassifier(random_state=rs, n_jobs=-1),
             "Decision Tree": DecisionTreeClassifier(random_state=rs), "AdaBoost": AdaBoostClassifier(random_state=rs),
             "LDA": LinearDiscriminantAnalysis(), "Logistic Regression": LogisticRegression(random_state=rs, max_iter=1000),
             "KNN": KNeighborsClassifier(), "MLP Classifier": MLPClassifier(random_state=rs, max_iter=200),
             "Gaussian Naive Bayes": GaussianNB()}
        if lgb: m["LightGBM"] = lgb.LGBMClassifier(random_state=rs, verbose=-1, n_jobs=-1)
    return m


def weighted(y, p, prob):
    pc, rc, _ = precision_recall_curve(y, prob)
    return dict(acc=accuracy_score(y, p), rec=recall_score(y, p, average="weighted", zero_division=0),
                prec=precision_score(y, p, average="weighted", zero_division=0),
                f1=f1_score(y, p, average="weighted", zero_division=0), prauc=auc(rc, pc))


def fit_eval(name, model, Xtr, ytr, Xte, yte, scale):
    if scale:
        s = StandardScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
    m = clone(model).fit(Xtr, ytr)
    p = m.predict(Xte)
    prob = m.predict_proba(Xte)[:, 1] if hasattr(m, "predict_proba") else p
    return weighted(yte, p, prob)


def run_paper_protocol():
    df = pd.read_csv(CSV)
    y = df["default.payment.next.month"]; X = df.drop(columns=["ID", "default.payment.next.month"])
    rows = []
    for tuned in (True, False):
        for name, model in table2_models(tuned).items():
            scale_in_fold = name == "Logistic Regression"   # as stated in the paper (Section 4.1)
            res = {}
            # P0: no oversampling, stratified 5-fold CV, weighted metrics (the protocol found by the replication)
            f = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
                f.append(fit_eval(name, model, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], scale_in_fold))
            res["P0 no oversampling, 5-fold CV"] = pd.DataFrame(f).mean()
            # P1: the literal text: z-score all rows, random oversampling of all rows, random 75/25 split
            Xs = StandardScaler().fit_transform(X)
            Xo, yo = RandomOverSampler(random_state=42).fit_resample(Xs, y)
            a, b, c, d = train_test_split(Xo, yo, test_size=.25, random_state=42)
            res["P1 oversample all, then 75/25 split"] = pd.Series(fit_eval(name, model, a, c, b, d, False))
            # P2: oversample all rows, then 5-fold CV (leaky CV)
            Xo2, yo2 = RandomOverSampler(random_state=42).fit_resample(X, y)
            Xo2, yo2 = pd.DataFrame(Xo2, columns=X.columns), pd.Series(yo2)
            f = [fit_eval(name, model, Xo2.iloc[tr], yo2.iloc[tr], Xo2.iloc[te], yo2.iloc[te], scale_in_fold)
                 for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Xo2, yo2)]
            res["P2 oversample all, then 5-fold CV"] = pd.DataFrame(f).mean()
            # P3: oversample inside each training fold only (clean oversampling), weighted metrics on real folds
            f = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
                Xt, yt = RandomOverSampler(random_state=42).fit_resample(X.iloc[tr], y.iloc[tr])
                f.append(fit_eval(name, model, Xt, yt, X.iloc[te], y.iloc[te], scale_in_fold))
            res["P3 oversample train folds only, 5-fold CV"] = pd.DataFrame(f).mean()
            paper = dict(zip(("rec", "f1", "acc", "prec", "prauc"), PAPER[name]))
            for proto, r in res.items():
                rows.append(dict(hyperparameters="tuned toward paper" if tuned else "library defaults", model=name,
                                 protocol=proto, accuracy=r.acc, recall_w=r.rec, precision_w=r.prec, f1_w=r.f1, pr_auc=r.prauc,
                                 paper_accuracy=paper["acc"], paper_f1=paper["f1"], paper_recall=paper["rec"], paper_prauc=paper["prauc"],
                                 abs_err_f1=abs(r.f1 - paper["f1"]), abs_err_accuracy=abs(r.acc - paper["acc"])))
            print("  done", "tuned" if tuned else "default", name, flush=True)
    full = pd.DataFrame(rows)
    show("Paper protocol test: every model and protocol", full, "all_results", "paper_protocol")
    summ = (full.groupby(["hyperparameters", "protocol"])[["abs_err_f1", "abs_err_accuracy"]].mean().reset_index()
            .sort_values(["hyperparameters", "abs_err_f1"]))
    show("Mean absolute error against paper Table 2 (lower = closer; this is the deciding table)", summ, "summary_error", "paper_protocol")


# ------------------------------------------------------------------ 2. second dataset
def run_second_dataset():
    from sklearn.datasets import fetch_openml
    d = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    X = d.data.copy(); y = (d.target == "bad").astype(int).to_numpy()
    cat = [c for c in X.columns if str(X[c].dtype) in ("category", "object")]
    num = [c for c in X.columns if c not in cat]
    print(f"German credit: {len(X)} rows, {y.mean():.1%} bad, {len(cat)} categorical and {len(num)} numeric columns")
    prep = lambda: ColumnTransformer([("n", StandardScaler(), num), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    clfs = {"logistic_regression": lambda: LogisticRegression(max_iter=2000),
            "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=0),
            "random_forest": lambda: RandomForestClassifier(300, random_state=0, n_jobs=-1),
            "extra_trees": lambda: ExtraTreesClassifier(300, random_state=0, n_jobs=-1)}

    def best_cut(yv, pv):
        grid = np.round(np.arange(.05, .951, .01), 2)
        f = [f1_score(yv, pv >= t, zero_division=0) for t in grid]
        return grid[int(np.argmax(f))]
    rows = []
    for seed in (101, 202, 303, 404, 505):
        idx = np.arange(len(X))
        itr, ite = train_test_split(idx, test_size=.2, random_state=seed, stratify=y)
        itr, iva = train_test_split(itr, test_size=.25, random_state=seed, stratify=y[itr])   # 60/20/20
        Xtr, Xva, Xte = (X.iloc[i] for i in (itr, iva, ite)); ytr, yva, yte = y[itr], y[iva], y[ite]
        p = prep().fit(Xtr); A, V, T = p.transform(Xtr), p.transform(Xva), p.transform(Xte)
        variants = {"baseline": (A, ytr, False), "class_weight": (A, ytr, True),
                    "random_oversampling": (*RandomOverSampler(random_state=seed).fit_resample(A, ytr), False),
                    "smote_onehot": (*SMOTE(random_state=seed, k_neighbors=5).fit_resample(A, ytr), False)}
        for cname, mk in clfs.items():
            for vname, (xa, ya, cw) in variants.items():
                m = mk()
                if cw: m.set_params(class_weight="balanced")
                m.fit(xa, ya)
                pv, pt = m.predict_proba(V)[:, 1], m.predict_proba(T)[:, 1]
                t = best_cut(yva, pv)
                rows.append(dict(seed=seed, model=cname, variant=vname, ap=average_precision_score(yte, pt),
                                 roc_auc=roc_auc_score(yte, pt), f1=f1_score(yte, pt >= t), threshold=t))
        # leaky: scale/encode all rows, oversample all rows, then random 60/20/20 split
        pa = prep().fit(X); Z = pa.transform(X)
        Zo, yo = RandomOverSampler(random_state=seed).fit_resample(Z, y)
        io = np.arange(len(Zo))
        a, e = train_test_split(io, test_size=.2, random_state=seed, stratify=yo)
        a, v = train_test_split(a, test_size=.25, random_state=seed, stratify=yo[a])
        for cname, mk in clfs.items():
            m = mk().fit(Zo[a], yo[a])
            pv, pt = m.predict_proba(Zo[v])[:, 1], m.predict_proba(Zo[e])[:, 1]
            t = best_cut(yo[v], pv)
            rows.append(dict(seed=seed, model=cname, variant="LEAKY (oversample all, then split)",
                             ap=average_precision_score(yo[e], pt), roc_auc=roc_auc_score(yo[e], pt), f1=f1_score(yo[e], pt >= t), threshold=t))
        print("  seed", seed, "done", flush=True)
    per = pd.DataFrame(rows)
    show("German credit, per seed", per, "per_seed", "second_dataset")
    summ = per.groupby(["variant", "model"])[["ap", "roc_auc", "f1"]].agg(["mean", "std"]).round(4)
    summ.columns = ["_".join(c) for c in summ.columns]
    show("German credit, mean and sample SD over 5 splits", summ.reset_index(), "summary", "second_dataset")


# ------------------------------------------------------------------ 3 + 4. neural, parallel on one GPU
def run_neural():
    import torch
    from concurrent.futures import ThreadPoolExecutor, as_completed
    device = os.environ.get("CR_DEVICE", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        print("!! No GPU. Runtime > Change runtime type > T4 GPU, then run again."); return
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", GIT_LFS_SKIP_SMUDGE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print("STEP 3: installing neural requirements (about 1 min) ...", flush=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO / "requirements.txt")], cwd=REPO)
    print("STEP 4: checking the saved datasets against their hashes ...", flush=True)
    sh([sys.executable, "-m", "creditrisk.deep_learning", "--validate-only"], cwd=REPO, env=env)
    print("STEP 5: training. Watch the lines starting with the heart symbol; fits and ETA should keep moving.", flush=True)
    epochs = os.environ.get("CR_EPOCHS", "100")
    fast = os.environ.get("CR_FAST") == "1"                       # local smoke test only
    seeds = [101, 202] if fast else BASE_SEEDS
    lrs, bss = ([1e-3], [512]) if fast else (TUNING_LRS, TUNING_BATCH_SIZES)
    workers = WORKERS or min(max(os.cpu_count() or 2, 2), 4)
    root = Path(os.environ.get("CR_RUNS", "/content/runs")); root.mkdir(parents=True, exist_ok=True)
    work = OUT / "neural"; work.mkdir(parents=True, exist_ok=True)
    models = ["transformer_classifier", "mlp_classifier"]          # heavy first

    def job(tag, model, seed, lr, bs):
        out = root / tag
        return dict(tag=tag, out=out, model=model, seed=seed, lr=lr, bs=bs)

    def run_job(j):
        if (j["out"] / "metrics.csv").exists():
            return j, "cached", 0.0
        t0 = time.time()
        cmd = [sys.executable, "-m", "creditrisk.deep_learning", "--input", "results/credit_card", "--output", str(j["out"]),
               "--device", device, "--epochs", epochs, "--patience", "15", "--batch-size", str(j["bs"]), "--learning-rate", str(j["lr"]),
               "--seeds", str(j["seed"]), "--models", j["model"], "--threads", "1"]
        if j["out"].exists(): shutil.rmtree(j["out"])
        j["out"].parent.mkdir(parents=True, exist_ok=True)
        log = open(str(j["out"]) + ".log", "w")
        r = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        return j, ("ok" if r.returncode == 0 else f"FAILED (see {j['out']}.log)"), time.time() - t0

    def heartbeat(jobs, stop, label, t0):
        import re
        total = len(jobs) * 6
        hb = float(os.environ.get("CR_HEARTBEAT", HEARTBEAT_SECONDS))
        while not stop.wait(hb):
            fits, running = 0, []
            for j in jobs:
                n = len(list(j["out"].glob("seed_*/*/*/complete.json"))) if j["out"].exists() else 0
                fits += n
                lg = Path(str(j["out"]) + ".log")
                if lg.exists() and not (j["out"] / "metrics.csv").exists() and j["out"].exists():
                    try: last = lg.read_text()[-800:].strip().splitlines()[-1]
                    except Exception: last = ""
                    m = re.search(r"seed_(\d+)/([a-z_]+)/[a-z_]+: epoch=(\d+) validation_AP=([\d.]+)", last)
                    where = f"last log line: {m.group(2)} epoch {m.group(3)}, validation AP {float(m.group(4)):.3f}" if m else "starting up"
                    running.append(f"{j['tag'].split('/')[-1]} fit {min(n + 1, 6)}/6 ({where})")
            el = time.time() - t0
            eta = f"{el / fits * (total - fits) / 60:.0f} min" if fits else "?"
            gpu = ""
            try:
                u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
                if u: gpu = f" | GPU {u.split(',')[0].strip()}% util, {u.split(',')[1].strip()} MiB"
            except Exception: pass
            print(f"  ♥ {time.strftime('%H:%M:%S')} [{label}] fits {fits}/{total} ({100 * fits // total}%) | elapsed {el / 60:.1f} min | ETA ~{eta}{gpu}", flush=True)
            for r in running: print("       running:", r, flush=True)

    def pool(jobs, label):
        print(f"\n[{label}] {len(jobs)} jobs, {workers} at a time, 6 training sets per job. A status line (♥) prints every {HEARTBEAT_SECONDS} s.", flush=True)
        import threading
        t0, done = time.time(), 0
        stop = threading.Event(); threading.Thread(target=heartbeat, args=(jobs, stop, label, t0), daemon=True).start()
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for f in as_completed(futs):
                j, status, dt = f.result(); done += 1
                el = time.time() - t0
                print(f"  [{done}/{len(jobs)}] {j['tag']}: {status} in {dt/60:.1f} min | elapsed {el/60:.1f} min | ETA {el/done*(len(jobs)-done)/60:.1f} min", flush=True)
        stop.set()

    def collect(jobs):
        frames = []
        for j in jobs:
            f = j["out"] / "metrics.csv"
            if f.exists():
                m = pd.read_csv(f); m["lr"], m["batch"], m["tag"] = j["lr"], j["bs"], j["tag"]; frames.append(m)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    SC = ["average_precision", "roc_auc", "f1", "precision", "recall", "accuracy", "balanced_accuracy"]

    def summarize(m, title, name, sub):
        s = m[m.policy == "validation_f1"]
        g = s.groupby(["method", "model"])[SC].agg(["mean", "std"]); g.columns = ["_".join(c) for c in g.columns]
        show(f"{title}: mean and sample SD over splits", g.reset_index(), name + "_mean_sd", sub)
        base = s[s.method == "real"][["seed", "model"] + SC]
        pr = s.merge(base, on=["seed", "model"], suffixes=("", "_real"))
        for c in ("average_precision", "f1"): pr["d_" + c] = pr[c] - pr[c + "_real"]
        pr.to_csv(OUT / sub / (name + "_paired_per_split.csv"), index=False)
        pg = pr.groupby(["method", "model"]).agg(d_ap_mean=("d_average_precision", "mean"), d_ap_sd=("d_average_precision", "std"),
                                                 d_f1_mean=("d_f1", "mean"), d_f1_sd=("d_f1", "std"), splits_better_AP=("d_average_precision", lambda x: int((x > 0).sum())), splits=("seed", "nunique"))
        show(f"{title}: paired difference to original-data baseline (same split)", pg.reset_index(), name + "_paired", sub)
        return s

    T0 = time.time()
    base_jobs = [job(f"base/{m}_seed{sd}", m, sd, 1e-3, 512) for m in models for sd in seeds] if "neural_base" in SECTIONS else []
    tune_jobs = [job(f"tune/{m}_lr{lr}_bs{bs}", m, TUNING_SEED, lr, bs) for m in models for lr in lrs for bs in bss] if "neural_tuning" in SECTIONS else []
    pool(base_jobs + tune_jobs, "neural base + tuning grid")
    if base_jobs:
        (OUT / "neural_base").mkdir(exist_ok=True)
        mb = collect(base_jobs); mb.to_csv(OUT / "neural_base" / "metrics_all.csv", index=False)
        summarize(mb, "Neural run, default recipe (lr 0.001, batch 512)", "base", "neural_base")
    if tune_jobs:
        (OUT / "neural_tuning").mkdir(exist_ok=True)
        mt = collect(tune_jobs); mt.to_csv(OUT / "neural_tuning" / "metrics_all.csv", index=False)
        s = mt[mt.policy == "validation_f1"]
        g = (s.groupby(["model", "lr", "batch"]).agg(validation_ap=("selected_validation_ap", "mean"), test_ap=("average_precision", "mean"), test_f1=("f1", "mean"),
                                                      epochs=("epochs_completed", "mean"), fit_seconds=("fit_seconds", "mean")).reset_index())
        show("Tuning grid: mean over the six training sets (winner = highest validation AP; test columns are for reporting only)", g, "grid_summary", "neural_tuning")
        gr = (s[s.method == "real"].groupby(["model", "lr", "batch"]).agg(validation_ap=("selected_validation_ap", "mean"), test_ap=("average_precision", "mean")).reset_index())
        show("Tuning grid: original-data training set only", gr, "grid_real_only", "neural_tuning")
        win = g.sort_values("validation_ap", ascending=False).groupby("model").head(1)
        show("Winning setting per classifier (by validation AP)", win, "winners", "neural_tuning")
        if RERUN_WINNER_ON_OTHER_SPLITS:
            wj = [job(f"winner/{w.model}_seed{sd}", w.model, sd, w.lr, int(w.batch)) for w in win.itertuples() for sd in seeds if sd != TUNING_SEED]
            pool(wj, "winners on the other splits")
            pieces = []
            for w in win.itertuples():
                tj = [x for x in tune_jobs if x["model"] == w.model and x["lr"] == w.lr and x["bs"] == int(w.batch)]
                pieces.append(collect(tj + [x for x in wj if x["model"] == w.model]))
            mw = pd.concat(pieces, ignore_index=True); mw.to_csv(OUT / "neural_tuning" / "winner_metrics_all.csv", index=False)
            summarize(mw, "Tuned winners", "winner", "neural_tuning")
    print(f"\nNeural sections finished in {(time.time() - T0) / 60:.1f} min")


# ------------------------------------------------------------------ run
for section, fn in (("paper_protocol", run_paper_protocol), ("second_dataset", run_second_dataset)):
    if section in SECTIONS:
        t0 = time.time(); print(f"\n################ {section} ################", flush=True)
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"!! section {section} failed: {e}")
        print(f"[{section}] {time.time() - t0:.0f} s")
if "neural_base" in SECTIONS or "neural_tuning" in SECTIONS:
    try:
        run_neural()
    except Exception as e:
        import traceback; traceback.print_exc(); print(f"!! neural sections failed: {e}")

archive = shutil.make_archive(str(OUT.parent / "credit_risk_missing_results"), "zip", OUT)
print("\nSaved", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
