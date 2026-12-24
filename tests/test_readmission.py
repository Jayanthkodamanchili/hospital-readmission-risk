import numpy as np
import pandas as pd
import pytest

from features import CATEGORICAL, DRUGS, LABELS, NUMERIC, build_features, icd9_group, split_by_patient
from train import make_pipeline, make_xgboost, original_feature, score, shap_by_feature, share_caught


def raw_visits(n=600):
    """Made-up visits with the same columns as the real file."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "patient_nbr": rng.integers(0, 300, n),
        "discharge_disposition_id": rng.choice([1, 3, 11], n),
        "age": rng.choice(["[0-10)", "[70-80)"], n),
        "readmitted": rng.choice(["<30", ">30", "NO"], n),
        "diag_1": rng.choice(["250.83", "428", "V57"], n), "diag_2": "401", "diag_3": None,
    })
    for name in set(NUMERIC) - {"age_mid", "prior_visits", "meds_changed"}:
        df[name] = rng.integers(0, 5, n)
    for name in DRUGS:
        df[name] = rng.choice(["No", "Up", "Down", "Steady"], n)
    for name in set(CATEGORICAL) - set(df.columns) - {"diag_1_group", "diag_2_group", "diag_3_group"}:
        df[name] = "a"
    return df


@pytest.mark.parametrize("code, group", [
    ("250.83", "diabetes"), ("428", "circulatory"), ("785", "circulatory"), ("486", "respiratory"),
    ("820", "injury"), ("V57", "other"), ("E909", "other"), ("276", "other"), (None, "missing"),
])
def test_icd9_group(code, group):
    assert icd9_group(code) == group


def test_build_features():
    raw = raw_visits()
    df = build_features(raw)
    assert "11" not in set(df["discharge_disposition_id"])  # patients who died are removed
    assert set(df["age_mid"]) == {5, 75}
    assert (df["target"] == (df["readmitted"] == "<30")).all()
    assert (df["diag_3_group"] == "missing").all()
    assert not df[NUMERIC + CATEGORICAL].isna().any().any()


def test_no_patient_in_both_parts():
    train, test = split_by_patient(build_features(raw_visits()), 0.2, seed=1)
    assert len(train) and len(test)
    assert not set(train["patient_nbr"]) & set(test["patient_nbr"])


def test_every_feature_has_a_label():
    assert set(LABELS) == set(NUMERIC + CATEGORICAL)


def test_scores():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    perfect = np.arange(10)[::-1] / 10
    assert share_caught(y, perfect, 0.20) == 1.0
    assert share_caught(y, perfect, 0.10) == 0.5
    assert score(y, perfect)["roc_auc"] == 1.0


def test_original_feature():
    assert original_feature("diag_1_group_cancer") == "diag_1_group"
    assert original_feature("change_Ch") == "change"


def test_shap_values_add_up_to_the_prediction():
    df = build_features(raw_visits())
    model = make_xgboost({"max_depth": 2, "n_estimators": 10}).fit(df, df["target"])
    rows = df.head(20)
    total = shap_by_feature(model, rows).sum(axis=1).to_numpy()
    margin = model["model"].predict(model["prepare"].transform(rows), output_margin=True)
    assert np.ptp(margin - total) < 1e-3  # they differ only by one constant, the base value


def test_unseen_category_is_handled():
    from sklearn.linear_model import LogisticRegression
    df = build_features(raw_visits())
    model = make_pipeline(LogisticRegression(max_iter=500)).fit(df, df["target"])
    new = df.head(1).assign(race="never seen")
    assert 0 <= model.predict_proba(new)[0, 1] <= 1
