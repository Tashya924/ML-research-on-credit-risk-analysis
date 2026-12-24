"""Dataset specifications and M5 Pro 64 GB run-mode configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title: str
    short_name: str
    pdf_filename: str
    kaggle_slug: str
    kaggle_kind: str  # "dataset" or "competition"
    kaggle_url: str
    raw_files: Tuple[str, ...]
    target_col: str
    id_cols: Tuple[str, ...]
    categorical_cols: Tuple[str, ...]
    description: str
    positive_label: str = "default"
    negative_label: str = "non-default"
    requires_customer_aggregation: bool = False
    date_col: str = ""
    # Max synthetic rows per split to cap extreme 578:1 fraud expansion if desired (None = exact 50/50)
    max_synthetic_rows_full: int = 200_000


DATASET_SPECS = {
    "creditcard_fraud": DatasetSpec(
        key="creditcard_fraud",
        title="ULB Credit Card Fraud Detection",
        short_name="CreditCardFraud",
        pdf_filename="CreditCardFraud_Publication_Report.pdf",
        kaggle_slug="mlg-ulb/creditcardfraud",
        kaggle_kind="dataset",
        kaggle_url="https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        raw_files=("creditcard.csv",),
        target_col="Class",
        id_cols=(),
        categorical_cols=(),
        description=(
            "284,807 European cardholder transactions over two days in September 2013 "
            "(492 frauds, 0.172% positive rate; 30 numeric predictors: Time, PCA components V1-V28, and Amount)."
        ),
        positive_label="fraud",
        negative_label="legitimate",
        max_synthetic_rows_full=180_000,
    ),
    "give_me_some_credit": DatasetSpec(
        key="give_me_some_credit",
        title="Give Me Some Credit (Consumer Delinquency)",
        short_name="GiveMeSomeCredit",
        pdf_filename="GiveMeSomeCredit_Publication_Report.pdf",
        kaggle_slug="GiveMeSomeCredit",
        kaggle_kind="competition",
        kaggle_url="https://www.kaggle.com/c/GiveMeSomeCredit",
        raw_files=("cs-training.csv",),
        target_col="SeriousDlqin2yrs",
        id_cols=("Unnamed: 0",),
        categorical_cols=(),
        description=(
            "150,000 consumer credit borrowers predicting 90+ days serious delinquency within two years "
            "(~6.68% default rate; 10 numeric predictors with ~19.8% missing MonthlyIncome and ~2.6% missing NumberOfDependents)."
        ),
        positive_label="delinquent",
        negative_label="current",
        max_synthetic_rows_full=100_000,
    ),
    "home_credit": DatasetSpec(
        key="home_credit",
        title="Home Credit Default Risk",
        short_name="HomeCredit",
        pdf_filename="HomeCredit_Publication_Report.pdf",
        kaggle_slug="home-credit-default-risk",
        kaggle_kind="competition",
        kaggle_url="https://www.kaggle.com/c/home-credit-default-risk",
        raw_files=("application_train.csv",),
        target_col="TARGET",
        id_cols=("SK_ID_CURR",),
        categorical_cols=(
            "NAME_CONTRACT_TYPE",
            "CODE_GENDER",
            "FLAG_OWN_CAR",
            "FLAG_OWN_REALTY",
            "NAME_TYPE_SUITE",
            "NAME_INCOME_TYPE",
            "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS",
            "NAME_HOUSING_TYPE",
            "OCCUPATION_TYPE",
            "WEEKDAY_APPR_PROCESS_START",
            "ORGANIZATION_TYPE",
            "FONDKAPREMONT_MODE",
            "HOUSETYPE_MODE",
            "WALLSMATERIAL_MODE",
            "EMERGENCYSTATE_MODE",
        ),
        description=(
            "307,511 loan applications with 120 mixed predictors (104 numeric, 16 categorical) "
            "and ~8.07% payment-difficulty rate, featuring substantial real-world missingness across bureau and housing columns."
        ),
        positive_label="default",
        negative_label="repaid",
        max_synthetic_rows_full=180_000,
    ),
    "amex_default": DatasetSpec(
        key="amex_default",
        title="American Express Default Prediction",
        short_name="AmexDefault",
        pdf_filename="AmexDefault_Publication_Report.pdf",
        kaggle_slug="amex-default-prediction",
        kaggle_kind="competition",
        kaggle_url="https://www.kaggle.com/competitions/amex-default-prediction",
        raw_files=("train_data.csv", "train_labels.csv"),
        target_col="target",
        id_cols=("customer_ID",),
        categorical_cols=(
            "B_30",
            "B_38",
            "D_114",
            "D_116",
            "D_117",
            "D_120",
            "D_126",
            "D_63",
            "D_64",
            "D_66",
            "D_68",
        ),
        description=(
            "458,913 unique credit-card customers aggregated from 5.53M monthly statement rows "
            "(~25.9% default rate; 188 behavioral features: 177 numeric + 11 categorical, plus statement_count), "
            "streamed to customer-level snapshots to prevent multi-statement customer leakage."
        ),
        positive_label="default",
        negative_label="non-default",
        requires_customer_aggregation=True,
        date_col="S_2",
        max_synthetic_rows_full=180_000,
    ),
}

DATASET_ORDER = (
    "give_me_some_credit",
    "creditcard_fraud",
    "home_credit",
    "amex_default",
)

STAGE_ORDER = (
    "eda",
    "leak_audit",
    "threshold_cv",
    "explainability",
    "balance_control",
    "generators",
    "neural",
    "report",
)


@dataclass(frozen=True)
class RunConfig:
    mode: str
    seeds: Tuple[int, ...]
    size_seeds: Tuple[int, ...]
    cv_folds: int
    diff_mlp_epochs: int
    diff_trf_epochs: int
    diff_steps: int
    diff_batch_size: int
    ctgan_def_epochs: int
    ctgan_all_epochs: int
    ctgan_all_max_fit_rows: int
    tvae_epochs: int
    ctgan_size_grid: Tuple[int, ...]
    neural_epochs: int
    neural_patience: int
    neural_batch_size: int
    neural_tune_lrs: Tuple[float, ...]
    neural_tune_batches: Tuple[int, ...]
    rf_estimators: int
    hgb_max_iter: int
    perm_repeats: int
    perm_max_rows: int
    c2st_max_rows: int
    # Cap training rows for generators/classifiers only in smoke mode; None in full/fast
    max_dataset_rows: int | None = None
    max_gen_rows_cap: int | None = None
    run_transformer_classifier: bool = True
    run_neural_tuning: bool = True


RUN_CONFIGS = {
    "full": RunConfig(
        mode="full",
        seeds=(101, 202, 303, 404, 505),
        size_seeds=(101, 202, 303),
        cv_folds=10,
        diff_mlp_epochs=600,
        diff_trf_epochs=150,
        diff_steps=100,
        diff_batch_size=256,
        ctgan_def_epochs=150,
        ctgan_all_epochs=80,
        ctgan_all_max_fit_rows=50_000,   # Stratified subsample for all-rows CTGAN fit on 150k-459k datasets -> fast overnight!
        tvae_epochs=150,
        ctgan_size_grid=(10_000, 50_000, 100_000),
        neural_epochs=80,
        neural_patience=12,
        neural_batch_size=512,
        neural_tune_lrs=(3e-4, 1e-3, 3e-3),
        neural_tune_batches=(256, 512, 1024),
        rf_estimators=150,
        hgb_max_iter=150,
        perm_repeats=10,
        perm_max_rows=15_000,
        c2st_max_rows=4_000,
        max_dataset_rows=None,
        max_gen_rows_cap=150_000,        # Prevents 350k+ training blowup on 578:1 fraud while preserving strong augmentation
        run_transformer_classifier=True,
        run_neural_tuning=True,
    ),
    "fast": RunConfig(
        mode="fast",
        seeds=(101, 202, 303),
        size_seeds=(101,),
        cv_folds=5,
        diff_mlp_epochs=300,
        diff_trf_epochs=80,
        diff_steps=50,
        diff_batch_size=256,
        ctgan_def_epochs=80,
        ctgan_all_epochs=50,
        ctgan_all_max_fit_rows=30_000,
        tvae_epochs=80,
        ctgan_size_grid=(10_000, 50_000),
        neural_epochs=40,
        neural_patience=8,
        neural_batch_size=512,
        neural_tune_lrs=(1e-3, 3e-3),
        neural_tune_batches=(512,),
        rf_estimators=100,
        hgb_max_iter=120,
        perm_repeats=5,
        perm_max_rows=10_000,
        c2st_max_rows=3_000,
        max_dataset_rows=None,
        max_gen_rows_cap=80_000,
        run_transformer_classifier=True,
        run_neural_tuning=True,
    ),
    "smoke": RunConfig(
        mode="smoke",
        seeds=(101, 202),
        size_seeds=(101,),
        cv_folds=3,
        diff_mlp_epochs=8,
        diff_trf_epochs=6,
        diff_steps=10,
        diff_batch_size=64,
        ctgan_def_epochs=3,
        ctgan_all_epochs=3,
        ctgan_all_max_fit_rows=1_200,
        tvae_epochs=3,
        ctgan_size_grid=(200, 500),
        neural_epochs=4,
        neural_patience=3,
        neural_batch_size=128,
        neural_tune_lrs=(1e-3, 3e-3),
        neural_tune_batches=(128,),
        rf_estimators=20,
        hgb_max_iter=30,
        perm_repeats=3,
        perm_max_rows=1_000,
        c2st_max_rows=500,
        max_dataset_rows=2_500,
        max_gen_rows_cap=1_200,
        run_transformer_classifier=True,
        run_neural_tuning=True,
    ),
}
