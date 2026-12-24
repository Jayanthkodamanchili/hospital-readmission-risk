"""Load the raw data, build features and split by patient."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Discharge codes for patients who died or went to hospice. They cannot be readmitted.
DIED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

NUMERIC = [
    "age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "prior_visits", "meds_changed",
]
CATEGORICAL = [
    "race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "medical_specialty", "max_glu_serum", "A1Cresult", "insulin", "metformin", "change",
    "diabetesMed", "diag_1_group", "diag_2_group", "diag_3_group",
]
LABELS = {
    "age_mid": "Age", "time_in_hospital": "Days in hospital", "num_lab_procedures": "Lab tests",
    "num_procedures": "Other procedures", "num_medications": "Medications",
    "number_outpatient": "Outpatient visits, past year", "number_emergency": "Emergency visits, past year",
    "number_inpatient": "Inpatient stays, past year", "number_diagnoses": "Number of diagnoses",
    "prior_visits": "All visits, past year", "meds_changed": "Diabetes drug doses changed",
    "race": "Race", "gender": "Gender", "admission_type_id": "Admission type code",
    "discharge_disposition_id": "Discharge destination code", "admission_source_id": "Admission source code",
    "medical_specialty": "Doctor's specialty", "max_glu_serum": "Glucose test", "A1Cresult": "A1C test",
    "insulin": "Insulin", "metformin": "Metformin", "change": "Any diabetes drug change",
    "diabetesMed": "On diabetes medication", "diag_1_group": "Main diagnosis",
    "diag_2_group": "Second diagnosis", "diag_3_group": "Third diagnosis",
}
DRUGS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "glipizide",
    "glyburide", "pioglitazone", "rosiglitazone", "acarbose", "insulin",
]
# (group, first code, last code, matching symptom code)
ICD9_GROUPS = [
    ("circulatory", 390, 459, 785), ("respiratory", 460, 519, 786), ("digestive", 520, 579, 787),
    ("genitourinary", 580, 629, 788), ("injury", 800, 999, None), ("musculoskeletal", 710, 739, None),
    ("cancer", 140, 239, None),
]


def icd9_group(code):
    """Turn a raw ICD-9 diagnosis code into a broad disease group."""
    if pd.isna(code):
        return "missing"
    code = str(code)
    if code[0] in "EV":  # external causes and supplementary codes
        return "other"
    number = int(float(code))
    if number == 250:
        return "diabetes"
    for name, first, last, symptom in ICD9_GROUPS:
        if first <= number <= last or number == symptom:
            return name
    return "other"


def build_features(raw):
    """Remove patients who cannot be readmitted and add the model's input columns."""
    df = raw[~raw["discharge_disposition_id"].isin(DIED_OR_HOSPICE)].copy()
    df["age_mid"] = df["age"].str.extract(r"(\d+)")[0].astype(int) + 5  # "[70-80)" becomes 75
    df["prior_visits"] = df[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)
    df["meds_changed"] = df[DRUGS].isin(["Up", "Down"]).sum(axis=1)
    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    df[CATEGORICAL] = df[CATEGORICAL].astype("string").fillna("missing").astype(object)
    df["target"] = (df["readmitted"] == "<30").astype(int)
    return df


def load(path):
    # keep_default_na=False because "None" is a real value here: the test was not taken.
    return build_features(pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False))


def split_by_patient(df, test_size, seed):
    """Split so that no patient appears in both parts."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    first, second = next(splitter.split(df, groups=df["patient_nbr"]))
    return df.iloc[first], df.iloc[second]
