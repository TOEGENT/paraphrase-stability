from pathlib import Path
import json
import matplotlib.pyplot as plt

from utils.for_analys import calculate_metrics, build_diagnostics,build_binary_diagnostics,calculate_binary_metrics


def analyze_preds(
    y_data_path: Path,
    pred_data_path: Path,
    split: str,
    binary: bool,
    name = None
):
    print(444,y_data_path,pred_data_path)
    pred_data_path = Path(pred_data_path)
    y_data_path = Path(y_data_path)

    predictor_dir = pred_data_path.parent
    metadata_dir = predictor_dir / "metadata" / split
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # Calculate metrics
    if not binary:
        metrics = calculate_metrics.calculate_metrics(y_data_path, pred_data_path)
    elif binary:
        metrics = calculate_binary_metrics.calculate_binary_metrics(y_data_path,pred_data_path)
    
    if not name:
        with open(metadata_dir / f"{y_data_path.parent.parent.name}_{split}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)
    elif name:
        with open(metadata_dir / f"{name}_{split}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)
    
    # Build diagnostics
    if not binary:
        diag = build_diagnostics.build_diagnostics(y_data_path, pred_data_path)
    elif binary:
        diag = build_binary_diagnostics.build_binary_diagnostics(y_data_path,pred_data_path)

    if not name:
        diag.savefig(
            metadata_dir / "diag.png",
            dpi=300,
            bbox_inches="tight"
        )

    elif name:
        diag.savefig(
            metadata_dir / f"{name}_diag.png",
            dpi=300,
            bbox_inches="tight"
        )
    plt.close(diag)

if __name__ == "__main__":
    analyze_preds(Path("src\\datasets_out_split\\ag_news\\val.parquet"),
                    Path("src\\predictions\\CatBoost\\val_predictions.parquet"),split="val")