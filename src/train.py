"""Train, tune, evaluate, and save a reproducible employee-attrition pipeline."""

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, RocCurveDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from preprocessing import load_and_clean, make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH, MODEL_PATH = ROOT / "data" / "employee_attrition_raw.csv", ROOT / "models" / "employee_attrition_model.joblib"
REPORTS, FIGURES, RANDOM_STATE = ROOT / "reports", ROOT / "figures", 42


def pipeline(model, num, cat):
    return Pipeline([("preprocess", make_preprocessor(num, cat)), ("model", model)])


def metrics(name, fitted, X_train, y_train, X_test, y_test):
    fitted.fit(X_train, y_train)
    pred, prob = fitted.predict(X_test), fitted.predict_proba(X_test)[:, 1]
    return {"Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred, zero_division=0), "Recall": recall_score(y_test, pred, zero_division=0), "F1-Score": f1_score(y_test, pred, zero_division=0), "ROC-AUC": roc_auc_score(y_test, prob)}


def schema(X_data, num, cat):
    result = {"feature_columns": X_data.columns.tolist(), "numeric": {}, "categorical": {}}
    for col in num:
        values = X_data[col].dropna(); result["numeric"][col] = {"min": float(values.min()), "max": float(values.max()), "default": float(values.median())}
    for col in cat:
        values = X_data[col].dropna().astype(str); result["categorical"][col] = {"options": sorted(values.unique().tolist()), "default": values.mode().iloc[0]}
    return result


def main():
    REPORTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    data, X, y, num, cat = load_and_clean(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1),
    }
    baseline = [metrics(name, pipeline(estimator, num, cat), X_train, y_train, X_test, y_test) for name, estimator in candidates.items()]
    search = RandomizedSearchCV(pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), num, cat), {"model__n_estimators": [150, 250, 350], "model__max_depth": [None, 10, 20], "model__min_samples_leaf": [1, 2, 4], "model__max_features": ["sqrt", 0.5]}, n_iter=12, scoring="f1", cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE), n_jobs=1, random_state=RANDOM_STATE)
    search.fit(X_train, y_train)
    final_model = search.best_estimator_
    pred, prob = final_model.predict(X_test), final_model.predict_proba(X_test)[:, 1]
    tuned = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred, zero_division=0), "Recall": recall_score(y_test, pred, zero_division=0), "F1-Score": f1_score(y_test, pred, zero_division=0), "ROC-AUC": roc_auc_score(y_test, prob), "CV_F1": search.best_score_}
    joblib.dump(final_model, MODEL_PATH)
    (REPORTS / "feature_schema.json").write_text(json.dumps(schema(X, num, cat), indent=2), encoding="utf-8")
    outcome = {"dataset_rows_after_cleaning_and_deduplication": len(data), "dataset_columns": 37, "train_rows": len(X_train), "test_rows": len(X_test), "baseline_results": baseline, "tuned_random_forest": tuned, "best_params": search.best_params_, "target_mapping": {"Current employee": 0, "Voluntary Resignation": 1}, "dropped_columns": ["Attrition", "Attrition_binary", "EmployeeNumber", "Application ID", "EmployeeCount", "Over18", "StandardHours", "Employee Source"]}
    (REPORTS / "metrics.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    pd.DataFrame(baseline).to_csv(REPORTS / "baseline_results.csv", index=False)
    (REPORTS / "classification_report.json").write_text(json.dumps(classification_report(y_test, pred, target_names=["Stay", "Leave"], output_dict=True), indent=2), encoding="utf-8")
    plt.figure(figsize=(8, 4)); sns.barplot(data=pd.DataFrame(baseline).melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score"), x="Model", y="Score", hue="Metric"); plt.ylim(0, 1); plt.xticks(rotation=15, ha="right"); plt.tight_layout(); plt.savefig(FIGURES / "model_comparison.png", dpi=160); plt.close()
    plt.figure(figsize=(5, 4)); sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues", xticklabels=["Stay", "Leave"], yticklabels=["Stay", "Leave"]); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(FIGURES / "confusion_matrix.png", dpi=160); plt.close()
    plt.figure(figsize=(5, 4)); RocCurveDisplay.from_predictions(y_test, prob); plt.tight_layout(); plt.savefig(FIGURES / "roc_curves.png", dpi=160); plt.close()
    importance = pd.DataFrame({"Feature": final_model.named_steps["preprocess"].get_feature_names_out(), "Importance": final_model.named_steps["model"].feature_importances_}).sort_values("Importance", ascending=False)
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
