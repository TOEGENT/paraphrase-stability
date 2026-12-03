from pathlib import Path

from utils.for_analys import analyze_preds
import pandas as pd
import importlib
import sys
def train_predict_analyze_pipe(
    train_path: Path,
    val_paths: list[Path],
    test_paths:list[Path],
    predictions_dir:Path,
    predictors_dir:Path,
    binary
):

    for module_file in sorted(predictors_dir.glob("*.py")):



        if module_file.stem.startswith("__"): 
            continue
        prediction_output_dir = predictions_dir / module_file.stem
        train_pred_path = prediction_output_dir/ "train_predictions.parquet"
        val_pred_dir = prediction_output_dir / "val_predictions"
        test_pred_dir = prediction_output_dir / "test_predictions"

        if not prediction_output_dir.exists():
            print(f"⏭️ {module_file.stem} не уже существует, обучаем")
            # Динамический импорт модуля по пути к файлу
            spec = importlib.util.spec_from_file_location(module_file.stem, module_file)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_file.stem] = module
            spec.loader.exec_module(module)
            # Проверка наличия функции
            if not hasattr(module, "train_predict"):
                print(f"⚠️ {module_file.stem}: нет функции train_predict, пропускаем")
                continue

            # Predictions
            prediction_output_dir.mkdir(parents=True,exist_ok=True)

            train_predictions,vals_predictions,tests_predictions = module.train_predict(train_path,val_paths,test_paths)


            # Save predictions
            val_pred_dir.mkdir(parents=True,exist_ok=True)
            test_pred_dir.mkdir(parents=True,exist_ok=True)

            if len(val_paths)!=len(vals_predictions):
                raise ValueError(
                    f"Количество val_paths ({len(val_paths)}) "
                    f"не совпадает с количеством vals_predictions ({len(vals_predictions)})"
                )
            for val_path,val_predictions in zip(val_paths,vals_predictions):

                dataset_name = val_path.parent.parent.name
                val_pred_path = val_pred_dir / f"{dataset_name}_val_preds.parquet"

                val_predictions = pd.DataFrame({"prediction": val_predictions})
                val_predictions.to_parquet(val_pred_path, index=False)

            for test_path,test_predictions in zip(test_paths,tests_predictions):

                dataset_name = test_path.parent.parent.name
                test_pred_path = test_pred_dir / f"{dataset_name}_test_preds.parquet"

                test_predictions = pd.DataFrame({"prediction": test_predictions})
                test_predictions.to_parquet(test_pred_path, index=False)

            train_predictions = pd.DataFrame({"prediction": train_predictions})

            train_predictions.to_parquet(train_pred_path, index=False)

        print(f"Вычисляем метрики для {module_file.stem}")
        for val_path in val_paths:

            dataset_name = val_path.parent.parent.name
            val_pred_path = val_pred_dir / f"{dataset_name}_val_preds.parquet"

            analyze_preds.analyze_preds(
                y_data_path=val_path,
                pred_data_path=val_pred_path,
                split = "val",
                binary = binary,
                name = dataset_name
            )  
        for test_path in test_paths:

            dataset_name = test_path.parent.parent.name
            test_pred_path = test_pred_dir / f"{dataset_name}_test_preds.parquet"

            analyze_preds.analyze_preds(
                y_data_path=test_path,
                pred_data_path=test_pred_path,
                split = "test",
                binary = binary,
                name = dataset_name
            )  
        # Analyze predictions
        analyze_preds.analyze_preds(
            y_data_path=train_path,
            pred_data_path=train_pred_path,
            split = "train",
            binary = binary
        )



