# =====================================================================================
# ONE-CELL COLAB SCRIPT: search for the exact settings behind Table 2 of Xu et al. (2024).
# Paste into ONE Colab cell and run (CPU runtime is fine; more cores = faster).
#
# What it does: for each of the 10 models it tries many hyperparameter settings and several
# cross-validation schemes (fold seeds, shuffled or not, mean-of-folds or pooled predictions),
# on the ORIGINAL data with NO oversampling. It counts how many of the paper's five columns
# (recall, F1, accuracy, precision, "PR-AUC") match to the paper's 2 decimals.
# Finding that made this script: the paper's "PR-AUC" column equals BALANCED ACCURACY of the
# hard predictions (= ROC-AUC of the 0/1 predictions), not a precision-recall area. So the
# script scores that column as balanced accuracy.
# Expected time: roughly 1-2 hours on a 2-core Colab CPU runtime (it prints progress per model).
# Output: the best setting per model, side by side with the paper, saved and downloaded as a zip.
# =====================================================================================
import os, sys, time, itertools, warnings, subprocess, shutil, json
warnings.filterwarnings("ignore")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=False)
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import recall_score, f1_score, accuracy_score, precision_score, balanced_accuracy_score
import lightgbm as lgb

FAST = os.environ.get("CR_FAST") == "1"          # local smoke test
OUT = Path(os.environ.get("CR_OUT", "/content/table2_search")); OUT.mkdir(parents=True, exist_ok=True)
REPO = Path(os.environ.get("CR_REPO", "/content/repo"))
if not (REPO / "UCI_Credit_Card.csv").exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/Tashya924/ML-research-on-credit-risk-analysis.git", str(REPO)], check=True,
                   env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"))
df = pd.read_csv(REPO / "UCI_Credit_Card.csv")
if FAST: df = df.sample(3000, random_state=0)
y = df["default.payment.next.month"].to_numpy(); X = df.drop(columns=["ID", "default.payment.next.month"]).to_numpy(float)
NCPU = os.cpu_count() or 2
print(f"{len(df)} rows, {NCPU} CPU cores. Progress lines print as each model finishes a batch.", flush=True)

PAPER = {  # recall, F1, accuracy, precision, "PR-AUC"
    "Gradient Boosting": (.82, .80, .82, .81, .66), "Random Forest": (.82, .80, .82, .81, .66), "Decision Tree": (.81, .80, .81, .80, .66),
    "AdaBoost": (.82, .79, .82, .81, .64), "LDA": (.81, .78, .81, .80, .61), "Logistic Regression": (.78, .68, .78, .61, .50),
    "KNN": (.75, .71, .75, .70, .54), "MLP Classifier": (.74, .73, .74, .72, .59), "Gaussian Naive Bayes": (.39, .39, .39, .74, .56),
    "LightGBM": (.79, .78, .79, .77, .63)}
COLS = ["recall_w", "f1_w", "accuracy", "precision_w", "balanced_acc(PR-AUC col)"]

def grid(**kw):
    ks = list(kw); return [dict(zip(ks, v)) for v in itertools.product(*[kw[k] for k in ks])]
def scaled(m, sc):
    return make_pipeline({"std": StandardScaler(), "minmax": MinMaxScaler()}[sc], m) if sc != "none" else m
F = lambda *a, **k: a  # noqa
def make(name, p, rs):
    sc = p.get("scale", "none"); q = {k: v for k, v in p.items() if k != "scale"}
    if name == "Gradient Boosting": m = GradientBoostingClassifier(random_state=rs, **q)
    elif name == "Random Forest": m = RandomForestClassifier(random_state=rs, n_jobs=1, **q)
    elif name == "Decision Tree": m = DecisionTreeClassifier(random_state=rs, **q)
    elif name == "AdaBoost": m = AdaBoostClassifier(random_state=rs, **q)
    elif name == "LDA": m = LinearDiscriminantAnalysis(**q)
    elif name == "Logistic Regression": m = LogisticRegression(random_state=rs, **q)
    elif name == "KNN": m = KNeighborsClassifier(n_jobs=1, **q)
    elif name == "MLP Classifier": m = MLPClassifier(random_state=rs, **q)
    elif name == "Gaussian Naive Bayes": m = GaussianNB(**q)
    else: m = lgb.LGBMClassifier(random_state=rs, verbose=-1, n_jobs=1, **q)
    return scaled(m, sc)

S = ["none", "std"]
GRIDS = {
    "Gradient Boosting": grid(n_estimators=[50, 100, 200], max_depth=[2, 3, 4], learning_rate=[.05, .1], scale=["none"]),
    "Random Forest": grid(n_estimators=[50, 100, 200], max_depth=[None, 8, 10, 12, 15], min_samples_leaf=[1, 2, 5], scale=["none"]),
    "Decision Tree": grid(max_depth=[3, 4, 5, 6, 7, 8, 9, 10, 12, None], min_samples_leaf=[1, 5, 10, 20, 50], criterion=["gini", "entropy"], scale=["none"]),
    "AdaBoost": grid(n_estimators=[50, 100, 200], learning_rate=[.5, 1.0], scale=["none"]),
    "LDA": grid(solver=["svd", "lsqr"], scale=S) + [dict(solver="lsqr", shrinkage="auto", scale=s) for s in S],
    "Logistic Regression": grid(C=[1e-5, 1e-4, 1e-3, 1e-2, .1, 1, 10], max_iter=[100, 1000], scale=S + ["minmax"]),
    "KNN": grid(n_neighbors=[3, 5, 7, 9, 11, 15, 25], weights=["uniform", "distance"], scale=S + ["minmax"]),
    "MLP Classifier": grid(hidden_layer_sizes=[(50,), (100,), (100, 50)], max_iter=[100, 200], alpha=[1e-4, 1e-2], scale=S),
    "Gaussian Naive Bayes": grid(var_smoothing=[1e-9, 1e-8, 1e-6, 1e-4, 1e-2], scale=S),
    "LightGBM": grid(n_estimators=[50, 100, 200], learning_rate=[.02, .05, .1], num_leaves=[8, 15, 31], max_depth=[-1, 3, 5], class_weight=[None, "balanced"], scale=["none"]),
}
if FAST:
    GRIDS = {k: v[:3] for k, v in GRIDS.items()}

def schemes(n_y):
    s = {}
    for sd in ([42, 0] if FAST else [42, 0, 1, 7, 123, 2024]):
        s[f"stratified shuffle seed {sd}"] = list(StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y))
        s[f"kfold shuffle seed {sd}"] = list(KFold(5, shuffle=True, random_state=sd).split(X, y))
    s["stratified no shuffle"] = list(StratifiedKFold(5).split(X, y)); s["kfold no shuffle"] = list(KFold(5).split(X, y))
    return s
SCH = schemes(len(y))

def metrics(yt, p):
    return np.array([recall_score(yt, p, average="weighted", zero_division=0), f1_score(yt, p, average="weighted", zero_division=0),
                     accuracy_score(yt, p), precision_score(yt, p, average="weighted", zero_division=0), balanced_accuracy_score(yt, p)])

def evaluate(name, p, rs, scheme_names):
    """fit once per fold per scheme; returns rows for both aggregations (mean of folds, pooled predictions)"""
    out, paper = [], np.array(PAPER[name])
    for sn in scheme_names:
        folds, pooled_y, pooled_p, per = SCH[sn], [], [], []
        for tr, te in folds:
            m = make(name, p, rs).fit(X[tr], y[tr]); pr = m.predict(X[te])
            per.append(metrics(y[te], pr)); pooled_y.append(y[te]); pooled_p.append(pr)
        for agg, v in (("mean of folds", np.mean(per, 0)), ("pooled", metrics(np.concatenate(pooled_y), np.concatenate(pooled_p)))):
            out.append(dict(model=name, params=json.dumps(p, default=str), random_state=rs, scheme=sn, aggregation=agg,
                            **{c: float(a) for c, a in zip(COLS, v)}, matches=int((np.round(v, 2) == paper).sum()), abs_err=float(np.abs(v - paper).sum())))
    return out

DETERMINISTIC = {"LDA", "KNN", "Gaussian Naive Bayes"}
t0 = time.time(); rows = []
stage1_scheme = ["stratified shuffle seed 42"]
print("\nSTAGE 1: every setting, paper-like scheme (stratified 5-fold, shuffle, seed 42)", flush=True)
for name, g in GRIDS.items():
    ts = time.time()
    res = Parallel(n_jobs=NCPU)(delayed(evaluate)(name, p, 42, stage1_scheme) for p in g)
    rows += [r for rr in res for r in rr]
    b = max((r for rr in res for r in rr), key=lambda r: (r["matches"], -r["abs_err"]))
    print(f"  {name}: {len(g)} settings in {time.time() - ts:.0f} s | best so far {b['matches']}/5 columns, abs err {b['abs_err']:.3f}, {b['params']} | total {(time.time() - t0) / 60:.1f} min", flush=True)
d1 = pd.DataFrame(rows)
print("\nSTAGE 2: top 3 settings per model under every scheme, aggregation and 2 model seeds", flush=True)
for name in GRIDS:
    top = d1[(d1.model == name) & (d1.aggregation == "mean of folds")].sort_values(["matches", "abs_err"], ascending=[False, True]).head(3)
    ts = time.time()
    jobs = [(json.loads(r.params), rs) for r in top.itertuples() for rs in ([42] if FAST or name in DETERMINISTIC else [42, 0])]
    res = Parallel(n_jobs=NCPU)(delayed(evaluate)(name, p, rs, list(SCH)) for p, rs in jobs)
    rows += [r for rr in res for r in rr]
    b = max((r for rr in res for r in rr), key=lambda r: (r["matches"], -r["abs_err"]))
    print(f"  {name}: {len(jobs)} runs x {len(SCH)} schemes in {time.time() - ts:.0f} s | best {b['matches']}/5, abs err {b['abs_err']:.3f} | total {(time.time() - t0) / 60:.1f} min", flush=True)
full = pd.DataFrame(rows); full.to_csv(OUT / "all_trials.csv", index=False)

best = (full.sort_values(["matches", "abs_err"], ascending=[False, True]).groupby("model").head(1).set_index("model").loc[list(PAPER)])
print("\n" + "=" * 120 + "\nBEST SETTING PER MODEL (matches = how many of the 5 paper columns agree at 2 decimals)\n" + "=" * 120)
tab = []
for name, r in best.iterrows():
    pv = PAPER[name]
    tab.append(dict(model=name, matches=f"{r.matches}/5", **{f"ours {c.split('(')[0]}": round(r[c], 3) for c in COLS}, **{f"paper {c.split('(')[0]}": v for c, v in zip(COLS, pv)},
                    settings=r.params, random_state=r.random_state, cv_scheme=r.scheme, aggregation=r.aggregation))
tab = pd.DataFrame(tab); tab.to_csv(OUT / "best_per_model.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 70)
print(tab.drop(columns=["settings", "random_state", "cv_scheme", "aggregation"]).to_string(index=False))
print("\nSettings behind each row:")
for r in tab.itertuples(): print(f"  {r.model}: {r.settings} | random_state={r.random_state} | {r.cv_scheme} | {r.aggregation}")
print(f"\nModels with all 5 columns matching: {sum(t.startswith('5') for t in tab.matches)} of 10. Total time {(time.time() - t0) / 60:.1f} min")
# every setting that matches 4 or 5 columns, for the report
full[full.matches >= 4].sort_values(["model", "matches", "abs_err"], ascending=[True, False, True]).to_csv(OUT / "near_matches.csv", index=False)
archive = shutil.make_archive(str(OUT), "zip", OUT); print("Saved", archive)
try:
    from google.colab import files; files.download(archive)
except Exception: pass
