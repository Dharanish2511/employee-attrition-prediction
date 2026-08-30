"""Generate reproducible exploratory data-analysis charts from the raw dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import load_and_clean

ROOT = Path(__file__).resolve().parents[1]
data, _, _, _, _ = load_and_clean(ROOT / "data" / "employee_attrition_raw.csv")
figures = ROOT / "figures"
figures.mkdir(exist_ok=True)

plt.figure(figsize=(5, 4)); sns.countplot(data=data, x="Attrition"); plt.title("Attrition class distribution"); plt.tight_layout(); plt.savefig(figures / "class_distribution.png", dpi=160); plt.close()
plt.figure(figsize=(5, 4)); sns.countplot(data=data, x="OverTime", hue="Attrition"); plt.title("Attrition by overtime"); plt.tight_layout(); plt.savefig(figures / "attrition_overtime.png", dpi=160); plt.close()
plt.figure(figsize=(10, 4)); sns.countplot(data=data, y="JobRole", hue="Attrition", order=data["JobRole"].value_counts().index); plt.title("Attrition by job role"); plt.tight_layout(); plt.savefig(figures / "attrition_job_role.png", dpi=160); plt.close()
plt.figure(figsize=(10, 8)); sns.heatmap(data.select_dtypes("number").corr(), cmap="coolwarm", center=0); plt.title("Numeric-feature correlation heatmap"); plt.tight_layout(); plt.savefig(figures / "correlation_heatmap.png", dpi=160); plt.close()
print("Saved EDA charts to figures/")
