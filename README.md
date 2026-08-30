# Employee Attrition Prediction

An academic classification project that estimates whether an employee belongs to the `Voluntary Resignation` class. It includes reproducible preprocessing, EDA visuals, baseline comparison, hyperparameter tuning, a saved inference pipeline, and a Streamlit UI.

## Problem and dataset

Attrition can disrupt workforce planning. The project predicts attrition from supplied employee-profile data; it identifies predictive associations, not causal effects. The included raw dataset, [`data/employee_attrition_raw.csv`](data/employee_attrition_raw.csv), has 23,436 rows and 37 columns. `Attrition` is mapped as `Current employee = 0` and `Voluntary Resignation = 1`.

## Preprocessing

The shared module removes unknown targets, safely converts numeric fields, normalizes known categories, and drops identifiers, constants, target-derived fields, and recruitment-source metadata. It removes duplicated modelling records after identifier removal before making a stratified 80/20 split. Median imputation, scaling, categorical imputation, and one-hot encoding are fitted inside each sklearn pipeline, so holdout data cannot leak into preprocessing. The final modelling sample contains 8,378 rows.

## Models and actual results

Logistic Regression, K-Nearest Neighbors, Decision Tree, and Random Forest are compared. Random Forest is then tuned using three-fold stratified `RandomizedSearchCV` on the training data only.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6808 | 0.2981 | 0.6982 | 0.4178 | 0.7575 |
| K-Nearest Neighbors | 0.8514 | 0.7826 | 0.1309 | 0.2243 | 0.7968 |
| Decision Tree | 0.9660 | 0.8893 | 0.9055 | 0.8973 | 0.9417 |
| Random Forest (baseline) | **0.9839** | **0.9960** | **0.9055** | **0.9486** | **0.9937** |

The tuned Random Forest (`n_estimators=250`, `max_depth=20`, `min_samples_leaf=2`, `max_features=0.5`) has holdout F1-score 0.9446 and CV F1-score 0.8250. It is saved as the final reproducible tuned pipeline, while the marginally higher baseline holdout result is transparently retained in the report.

See [`reports/metrics.json`](reports/metrics.json), [`reports/classification_report.json`](reports/classification_report.json), [`reports/feature_importance.csv`](reports/feature_importance.csv), and [`figures/`](figures) for detailed evidence.

## Run locally

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

On macOS/Linux activate with `source .venv/bin/activate`.

## Structure

```text
app.py                    Streamlit UI
data/                     Included source data
figures/                  EDA and model visualizations
models/                   Saved preprocessing + classifier pipeline
reports/                  Metrics, schema, feature importance
src/preprocessing.py      Shared leakage-safe preparation
src/train.py              Baselines, tuning, evaluation and saving
src/evaluate.py           Prints saved-run metrics
```

## Limitations and responsible use

The source data has heavy duplication before cleaning and only one supplied-dataset evaluation. Validate externally and review fairness before any real-world use. The UI is educational only and must not automate employment decisions.
