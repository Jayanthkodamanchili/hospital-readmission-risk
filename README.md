# Hospital readmission risk

[![tests](https://github.com/Jayanthkodamanchili/hospital-readmission-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/Jayanthkodamanchili/hospital-readmission-risk/actions/workflows/tests.yml)

Predicts which patients with diabetes are likely to be back in hospital within 30 days, and shows why. It is trained on 99,343 real visits to US hospitals.

**The 20% of visits the model scores riskiest contain 39% of all readmissions, about twice what random selection would find.**

![Chart of readmissions found by reviewing the riskiest visits first](images/readmissions_found.png)

## Results

Measured on 19,802 visits by patients the model never saw in training:

| Model | ROC-AUC | PR-AUC | Readmissions in riskiest 20% |
|---|---|---|---|
| Random selection | 0.500 | 0.114 | 20.0% |
| Logistic regression | 0.665 | 0.220 | 38.7% |
| **XGBoost** | **0.674** | **0.239** | **39.2%** |

XGBoost is only slightly better than logistic regression. The ROC-AUC gain is real but small (95% interval: 0.005 to 0.015), which suggests the data, not the choice of model, limits accuracy.

## Dashboard

The Streamlit dashboard lists visits by risk and uses SHAP values to explain each score.

![Dashboard with a list of visits by risk and an explanation of one score](images/dashboard.png)

Across the test set, where the patient was discharged to and the number of inpatient stays in the past year influence the score most:

![Bar chart of the ten most influential features](images/top_features.png)

## Run it

You need Python 3.13.

```bash
pip install -r requirements.txt
python download_data.py
python train.py
streamlit run app.py
```

Training takes about a minute and writes `results.json`, the charts and the model. To run the tests, use `pip install pytest`, then `pytest`.

## How it works

1. **Clean:** remove visits that ended in death or hospice care, because those patients cannot be readmitted.
2. **Build features:** group hundreds of ICD-9 diagnosis codes into broad disease groups, and count past visits and medication changes.
3. **Split by patient:** some patients have several visits, so each patient's visits all go to either training or testing. Otherwise the score would look better than it is.
4. **Choose settings:** compare six XGBoost settings on a separate validation set. The test set does not influence the choice.
5. **Explain:** calculate SHAP values, adding one-hot columns back into the original feature.

| File | Purpose |
|---|---|
| `features.py` | Cleaning, features and patient split |
| `train.py` | Training, evaluation and charts |
| `app.py` | Dashboard |
| `tests/` | Tests, run on every push by GitHub Actions |

## Limitations

- The data is from 1999 to 2008 and covers only patients with diabetes, so the model is not suitable for current clinical use.
- Race and gender are model inputs. Performance has not been compared across groups, which would be essential before any real use.
- SHAP values show what drives the model's score, not what causes readmission.

## Data

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296), UCI Machine Learning Repository, [doi.org/10.24432/C5230J](https://doi.org/10.24432/C5230J), licensed under CC BY 4.0. The code is under the [MIT License](LICENSE).
