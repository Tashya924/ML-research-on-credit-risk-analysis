"""Classical classifier factories optimized for Apple Silicon M5 Pro multi-core CPU."""

import lightgbm as lgb
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from .config import RunConfig

CORE_MODELS = (
    "logistic_regression",
    "hist_gradient_boosting",
    "random_forest",
    "extra_trees",
)


def make_core_models(seed: int, cfg: RunConfig, n_jobs: int) -> dict:
    """Four primary benchmark classifiers matching our verified UCI protocol."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, solver="lbfgs", random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=cfg.hgb_max_iter,
            learning_rate=0.07,
            max_leaf_nodes=20,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=cfg.rf_estimators,
            min_samples_leaf=3,
            n_jobs=n_jobs,
            random_state=seed,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=cfg.rf_estimators,
            min_samples_leaf=3,
            n_jobs=n_jobs,
            random_state=seed,
        ),
    }


def make_broad_leak_models(seed: int, cfg: RunConfig, n_jobs: int) -> dict:
    """10-classifier broad suite for Round-1 leakage gap quantification."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=600, random_state=seed),
        "LDA": LinearDiscriminantAnalysis(),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=min(cfg.rf_estimators, 100), n_jobs=n_jobs, random_state=seed),
        "Extra Trees": ExtraTreesClassifier(n_estimators=min(cfg.rf_estimators, 100), n_jobs=n_jobs, random_state=seed),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=seed),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=cfg.hgb_max_iter, random_state=seed),
        "LightGBM": lgb.LGBMClassifier(n_estimators=100, learning_rate=0.07, n_jobs=n_jobs, verbose=-1, random_state=seed),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def selection_proxy(seed: int) -> HistGradientBoostingClassifier:
    """Fixed small validation-only proxy for AGSS density / diffusion selection."""
    return HistGradientBoostingClassifier(
        max_iter=80,
        max_leaf_nodes=15,
        learning_rate=0.08,
        early_stopping=False,
        random_state=seed,
    )
