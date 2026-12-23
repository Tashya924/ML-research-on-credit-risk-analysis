#!/usr/bin/env python3
"""Generates schema-exact miniature synthetic datasets for all 4 Kaggle schemas so the entire
8-stage pipeline + all 4 PDF reports can be smoke-tested end-to-end in ~2-3 minutes without
downloading 18 GB of raw Kaggle archives."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from creditbench.config import DATASET_SPECS


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def make_creditcard_fraud(out_dir: Path, n: int = 1600, seed: int = 42):
    rng = np.random.default_rng(seed)
    d = out_dir / "creditcard_fraud"
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"Time": np.sort(rng.uniform(0, 172792, size=n))})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(0, 1.2, size=n)
    df["Amount"] = np.exp(rng.normal(3.2, 1.4, size=n)).clip(0.0, 25000.0)
    # Signal in V14, V17, V12, V10 (matching real ULB fraud structure) + ~6% positives for smoke split feasibility
    logit = -3.1 - 0.9 * df["V14"] - 0.7 * df["V17"] - 0.5 * df["V12"] + 0.4 * df["V4"]
    p = _sigmoid(logit)
    df["Class"] = (rng.random(n) < p).astype(int)
    # Inject a few exact duplicate feature rows to exercise duplicate-safe StratifiedGroupKFold
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    df.to_csv(d / "creditcard.csv", index=False)


def make_give_me_some_credit(out_dir: Path, n: int = 1600, seed: int = 43):
    rng = np.random.default_rng(seed)
    d = out_dir / "give_me_some_credit"
    d.mkdir(parents=True, exist_ok=True)
    util = np.exp(rng.normal(-1.4, 1.1, size=n)).clip(0, 5.0)
    age = rng.integers(21, 88, size=n)
    p30 = rng.poisson(0.25, size=n)
    p60 = rng.poisson(0.08, size=n)
    p90 = rng.poisson(0.09, size=n)
    debt = np.exp(rng.normal(-1.0, 1.0, size=n)).clip(0, 20.0)
    income = np.exp(rng.normal(8.6, 0.7, size=n)).round(0)
    open_l = rng.integers(0, 25, size=n)
    real_e = rng.integers(0, 6, size=n)
    deps = rng.poisson(0.8, size=n).astype(float)

    logit = -2.8 + 1.1 * util + 0.9 * p90 + 0.5 * p30 - 0.025 * age - 0.00005 * income
    y = (rng.random(n) < _sigmoid(logit)).astype(int)

    # Inject exact real-world missingness (~19.8% MonthlyIncome, ~2.6% NumberOfDependents)
    income[rng.random(n) < 0.198] = np.nan
    deps[rng.random(n) < 0.026] = np.nan

    df = pd.DataFrame(
        {
            "Unnamed: 0": np.arange(1, n + 1),
            "SeriousDlqin2yrs": y,
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": p30,
            "DebtRatio": debt,
            "MonthlyIncome": income,
            "NumberOfOpenCreditLinesAndLoans": open_l,
            "NumberOfTimes90DaysLate": p90,
            "NumberRealEstateLoansOrLines": real_e,
            "NumberOfTime60-89DaysPastDueNotWorse": p60,
            "NumberOfDependents": deps,
        }
    )
    df.to_csv(d / "cs-training.csv", index=False)


def make_home_credit(out_dir: Path, n: int = 1600, seed: int = 44):
    rng = np.random.default_rng(seed)
    d = out_dir / "home_credit"
    d.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SPECS["home_credit"]

    data = {"SK_ID_CURR": np.arange(100001, 100001 + n)}
    # Key real Home Credit numeric features
    ext1 = rng.beta(2.2, 2.0, size=n)
    ext2 = rng.beta(2.5, 2.0, size=n)
    ext3 = rng.beta(2.2, 2.2, size=n)
    days_birth = -rng.integers(7500, 25000, size=n)
    days_emp = -rng.integers(100, 12000, size=n)
    amt_inc = np.exp(rng.normal(11.8, 0.5, size=n))
    amt_cred = np.exp(rng.normal(13.0, 0.6, size=n))
    amt_ann = amt_cred * rng.uniform(0.03, 0.09, size=n)
    data.update(
        {
            "AMT_INCOME_TOTAL": amt_inc,
            "AMT_CREDIT": amt_cred,
            "AMT_ANNUITY": amt_ann,
            "AMT_GOODS_PRICE": amt_cred * rng.uniform(0.85, 1.0, size=n),
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_emp,
            "EXT_SOURCE_1": np.where(rng.random(n) < 0.45, np.nan, ext1),
            "EXT_SOURCE_2": np.where(rng.random(n) < 0.02, np.nan, ext2),
            "EXT_SOURCE_3": np.where(rng.random(n) < 0.20, np.nan, ext3),
            "CNT_CHILDREN": rng.poisson(0.4, size=n),
            "CNT_FAM_MEMBERS": rng.integers(1, 6, size=n),
            "REGION_RATING_CLIENT": rng.integers(1, 4, size=n),
        }
    )
    for k in range(1, 15):
        v = rng.normal(0, 1, size=n)
        v[rng.random(n) < 0.15] = np.nan
        data[f"BUREAU_FEAT_{k}"] = v

    cat_choices = {
        "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
        "CODE_GENDER": ["F", "M"],
        "FLAG_OWN_CAR": ["N", "Y"],
        "FLAG_OWN_REALTY": ["Y", "N"],
        "NAME_TYPE_SUITE": ["Unaccompanied", "Family", "Spouse, partner", None],
        "NAME_INCOME_TYPE": ["Working", "Commercial associate", "Pensioner", "State servant"],
        "NAME_EDUCATION_TYPE": ["Secondary / secondary special", "Higher education", "Incomplete higher"],
        "NAME_FAMILY_STATUS": ["Married", "Single / not married", "Civil marriage", "Separated"],
        "NAME_HOUSING_TYPE": ["House / apartment", "With parents", "Municipal apartment", "Rented apartment"],
        "OCCUPATION_TYPE": ["Laborers", "Core staff", "Sales staff", "Managers", None],
        "WEEKDAY_APPR_PROCESS_START": ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY"],
        "ORGANIZATION_TYPE": ["Business Entity Type 3", "Self-employed", "Medicine", "Government"],
        "FONDKAPREMONT_MODE": ["reg oper account", "org spec account", None],
        "HOUSETYPE_MODE": ["block of flats", "specific housing", None],
        "WALLSMATERIAL_MODE": ["Panel", "Stone, brick", "Block", None],
        "EMERGENCYSTATE_MODE": ["No", "Yes", None],
    }
    for c in spec.categorical_cols:
        vals = cat_choices[c]
        data[c] = rng.choice(vals, size=n)

    logit = -0.3 - 2.6 * ext2 - 2.1 * ext3 - 1.1 * ext1 + 0.00005 * days_birth + 0.4 * (np.array(data["CODE_GENDER"]) == "M")
    data["TARGET"] = (rng.random(n) < _sigmoid(logit)).astype(int)
    pd.DataFrame(data).to_csv(d / "application_train.csv", index=False)


def make_amex_default(out_dir: Path, n_customers: int = 1200, seed: int = 45):
    """Creates multi-statement train_data.csv + train_labels.csv to exercise streaming aggregation."""
    rng = np.random.default_rng(seed)
    d = out_dir / "amex_default"
    d.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SPECS["amex_default"]

    cust_ids = [f"C{i:06d}" for i in range(n_customers)]
    # Customer latent risk
    risk = rng.normal(0, 1, size=n_customers)
    y_cust = (rng.random(n_customers) < _sigmoid(-1.1 + 1.6 * risk)).astype(int)
    pd.DataFrame({"customer_ID": cust_ids, "target": y_cust}).to_csv(d / "train_labels.csv", index=False)

    # 3 to 5 monthly statements per customer -> ~4,800 statement rows
    rows = []
    dates = ["2017-10-15", "2017-11-15", "2017-12-15", "2018-01-15", "2018-02-15"]
    for idx, cid in enumerate(cust_ids):
        n_st = int(rng.integers(3, 6))
        r = risk[idx]
        for s_i in range(n_st):
            row = {"customer_ID": cid, "S_2": dates[s_i]}
            row["P_2"] = float(np.clip(0.65 - 0.25 * r + rng.normal(0, 0.12), 0.0, 1.0))
            row["D_39"] = float(max(0.0, 0.15 + 0.20 * r + rng.normal(0, 0.15)))
            row["B_1"] = float(np.clip(0.12 + 0.18 * r + rng.normal(0, 0.10), 0.0, 1.5))
            row["B_2"] = float(np.clip(0.8 - 0.25 * r + rng.normal(0, 0.15), 0.0, 1.0))
            row["R_1"] = float(max(0.0, 0.05 + 0.22 * r + rng.normal(0, 0.12)))
            for j in range(1, 21):
                v = float(rng.normal(0.2 * r if j <= 5 else 0.0, 1.0))
                row[f"D_{40 + j}"] = np.nan if rng.random() < 0.12 else v
            for c in spec.categorical_cols:
                if c in ("D_63", "D_64"):
                    row[c] = rng.choice(["CO", "CR", "CL", "O", "U", None])
                else:
                    row[c] = rng.choice(["0.0", "1.0", "2.0", None])
            rows.append(row)
    pd.DataFrame(rows).to_csv(d / "train_data.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    make_creditcard_fraud(args.out)
    make_give_me_some_credit(args.out)
    make_home_credit(args.out)
    make_amex_default(args.out)
    print(f"Generated schema-exact smoke datasets in {args.out}")


if __name__ == "__main__":
    main()
