"""Print the persisted model's holdout metrics produced by src/train.py."""
import json
from pathlib import Path

metrics = json.loads((Path(__file__).resolve().parents[1] / "reports" / "metrics.json").read_text(encoding="utf-8"))
print("Final tuned Random Forest holdout metrics")
for name, value in metrics["tuned_random_forest"].items():
    print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")
