"""Dashboard for exploring predictions. Run `python train.py` first, then `streamlit run app.py`."""
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from features import CATEGORICAL, LABELS
from train import shap_by_feature

HERE = Path(__file__).parent
st.set_page_config(page_title="Readmission risk", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_visits():
    text = {name: str for name in CATEGORICAL}
    visits = pd.read_csv(HERE / "sample_visits.csv", dtype=text, keep_default_na=False, low_memory=False)
    visits["risk"] = load_model().predict_proba(visits)[:, 1]
    return visits.sort_values("risk", ascending=False).reset_index(drop=True)


st.title("30-day readmission risk")
if not (HERE / "model.joblib").exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()

visits = load_visits()
st.caption("500 test visits that the model never saw in training, sorted from highest to lowest risk.")
left, right = st.columns(2)

with left:
    table = visits[["risk", "age", "number_inpatient", "time_in_hospital", "diag_1_group"]].copy()
    table["risk"] *= 100
    st.dataframe(table, height=430, column_config={
        "risk": st.column_config.NumberColumn("Risk", format="%.1f%%"),
        "age": "Age",
        "number_inpatient": "Inpatient stays, past year",
        "time_in_hospital": "Days in hospital",
        "diag_1_group": "Main diagnosis",
    })

with right:
    row = st.number_input("Visit to explain (row number)", 0, len(visits) - 1, 0)
    visit = visits.loc[[row]]
    st.metric("Predicted risk of readmission within 30 days", f"{visit['risk'].iloc[0]:.1%}")
    effect = shap_by_feature(load_model(), visit).iloc[0]
    effect = effect.loc[effect.abs().nlargest(8).index]
    bars = pd.DataFrame({"feature": [f"{LABELS[name]}: {visit[name].iloc[0]}" for name in effect.index],
                         "SHAP value": effect.to_numpy()})
    st.write("What raises (+) or lowers (−) this risk, as SHAP values:")
    st.altair_chart(alt.Chart(bars, height=300).mark_bar(color="#257de0", size=18).encode(
        x="SHAP value:Q", y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260))))
