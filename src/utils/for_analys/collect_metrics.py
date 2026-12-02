import json
import pandas as pd
from pathlib import Path

def collect_metrics(predictions_dir: Path):
    rows = []

    for metrics_file in predictions_dir.rglob("*metrics.json"):
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        # Название модели — папка непосредственно перед metadata/train/val
        parts = metrics_file.relative_to(predictions_dir).parts
        model_name = parts[0]
        name = metrics_file.name

        rows.append({
            "model": model_name,
            "name": name,
            **metrics
        })

    df = pd.DataFrame(rows)

    if df.empty:
        print("metrics.json не найдены")
        return df

    df = df.sort_values(["model", "name"]).reset_index(drop=True)
    df.to_csv(predictions_dir/f"{predictions_dir.parent.parent.name}_metrics_comparison.csv", index=False)

