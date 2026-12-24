"""Train and evaluate the 30-day readmission model.

Usage: python train.py
Reads data/diabetic_data.csv. Writes results.json, images/*.png, model.joblib and sample_visits.csv.
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import CATEGORICAL, LABELS, NUMERIC, load, split_by_patient

HERE = Path(__file__).parent
SEED = 42
BLUE, INK, MUTED = "#257de0", "#0b0b0b", "#898781"


def make_pipeline(model):
    prepare = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100, sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def make_xgboost(params):
    return make_pipeline(XGBClassifier(
        **params, subsample=0.8, colsample_bytree=0.5, min_child_weight=10, random_state=SEED, n_jobs=-1))


def share_caught(y, risk, share):
    """Share of all readmissions found in the given share of visits with the highest risk."""
    top = np.argsort(-risk, kind="stable")[: int(len(risk) * share)]
    return float(y[top].sum() / y.sum())


def score(y, risk):
    return {
        "roc_auc": round(float(roc_auc_score(y, risk)), 3),
        "pr_auc": round(float(average_precision_score(y, risk)), 3),
        "readmissions_in_riskiest_20pct": round(share_caught(y, risk, 0.20), 3),
    }


def auc_gain_interval(test, risk_a, risk_b, rounds=500):
    """95% interval for the AUC gain of a over b, resampling whole patients."""
    rng = np.random.default_rng(SEED)
    y = test["target"].to_numpy()
    rows = list(pd.Series(np.arange(len(test))).groupby(test["patient_nbr"].to_numpy()).indices.values())
    gains = []
    for _ in range(rounds):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        gains.append(roc_auc_score(y[pick], risk_a[pick]) - roc_auc_score(y[pick], risk_b[pick]))
    return [round(float(v), 3) for v in np.percentile(gains, [2.5, 97.5])]


def choose_settings(train):
    """Pick XGBoost settings on a validation set, so the test set is only used once."""
    fit, validation = split_by_patient(train, 0.20, SEED + 1)
    best_auc, best = 0.0, None
    for depth in (3, 4, 6):
        for rate, trees in ((0.05, 400), (0.03, 800)):
            params = {"max_depth": depth, "learning_rate": rate, "n_estimators": trees}
            model = make_xgboost(params).fit(fit, fit["target"])
            auc = roc_auc_score(validation["target"], model.predict_proba(validation)[:, 1])
            print(f"{params}  validation AUC {auc:.4f}")
            if auc > best_auc:
                best_auc, best = auc, params
    return best


def shap_by_feature(model, rows):
    """SHAP values, with one-hot columns added back up into their original feature."""
    values = shap.TreeExplainer(model["model"]).shap_values(model["prepare"].transform(rows))
    encoded = model["prepare"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL)
    owners = NUMERIC + [original_feature(column) for column in encoded]
    return pd.DataFrame(values, columns=owners).T.groupby(level=0).sum().T


def original_feature(column):
    """Map a one-hot column such as "race_Asian" back to "race"."""
    return max((name for name in CATEGORICAL if column.startswith(name + "_")), key=len)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)


def plot_gains(y, risk, path):
    shares = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(shares * 100, [100 * share_caught(y, risk, s) for s in shares], color=BLUE, lw=2)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1.5, ls="--")
    caught = 100 * share_caught(y, risk, 0.20)
    ax.plot(20, caught, "o", color=BLUE, ms=9, mec="white", mew=2)
    ax.annotate(f"Riskiest 20% of visits:\n{caught:.0f}% of readmissions", (20, caught), (4, 66), color=INK)
    ax.text(62, 87, "Model", color=INK)
    ax.text(64, 55, "Random selection", color=INK)
    ax.set(xlabel="Visits reviewed, riskiest first (%)", ylabel="Readmissions found (%)",
           xlim=(0, 100), ylim=(0, 102))
    ax.set_title("Readmissions found by reviewing the riskiest visits first", loc="left", color=INK)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    style(ax)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_features(impact, path):
    impact = impact.rename(LABELS).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(impact.index, impact.to_numpy(), color=BLUE, height=0.6)
    ax.set_title("Features with the most influence on predictions", loc="left", color=INK)
    ax.set_xlabel("Average size of SHAP value (log-odds)")
    ax.grid(axis="x", color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", colors=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load(HERE / "data" / "diabetic_data.csv")
    train, test = split_by_patient(df, 0.20, SEED)
    settings = choose_settings(train)

    model = make_xgboost(settings).fit(train, train["target"])
    baseline = make_pipeline(LogisticRegression(max_iter=3000)).fit(train, train["target"])
    y = test["target"].to_numpy()
    risk = model.predict_proba(test)[:, 1]
    baseline_risk = baseline.predict_proba(test)[:, 1]

    impact = shap_by_feature(model, test.sample(3000, random_state=SEED)).abs().mean().nlargest(10)
    results = {
        "visits": len(df),
        "patients": int(df["patient_nbr"].nunique()),
        "readmitted_within_30_days": round(float(df["target"].mean()), 3),
        "test_visits": len(test),
        "chosen_settings": settings,
        "logistic_regression": score(y, baseline_risk),
        "xgboost": score(y, risk),
        "auc_gain_95pct_interval": auc_gain_interval(test, risk, baseline_risk),
        "top_features": list(impact.index),
    }

    (HERE / "images").mkdir(exist_ok=True)
    plot_gains(y, risk, HERE / "images" / "readmissions_found.png")
    plot_features(impact, HERE / "images" / "top_features.png")
    joblib.dump(model, HERE / "model.joblib")
    test.sample(500, random_state=SEED).to_csv(HERE / "sample_visits.csv", index=False)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
