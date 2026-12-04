from pipelines import (
    make_dataset_analysis_pipeline,
    make_dataset_pipeline,
    train_predict_analyze_pipe
)

from utils.for_datasets import (
    check_dataset_schemas,
    split_dataset,
    
    
)

from utils.for_analys import collect_metrics,analyze_label_dataset

from utils import convert_jsonl_to_parquet, make_k_binary
import config

from pathlib import Path
import pandas as pd
import importlib
import sys

inputs_file = config.LYR_TRAIN_PATH,config.CARER_TRAIN_PATH,config.AG_NEWS_TRAIN_PATH
outputs_folder = config.DATASETS_OUT_DIR / "LYR",config.DATASETS_OUT_DIR / "CARER",config.DATASETS_OUT_DIR / "ag_news"
print(outputs_folder)
label_maps = config.LYR_LABEL_MAP,config.CARER_LABEL_MAP,config.AG_NEWS_LABEL_MAP


#check_dataset_schemas(config.DATASETS_IN_DIR,config.DATASETS_SCHEMA)

binary_val_paths = []
cont_val_paths = []
binary_train_paths = []
cont_train_paths = []
binary_test_paths = []
cont_test_paths = []
for input_file, output_folder, label_map in zip(inputs_file,outputs_folder,label_maps):

    
    #make_dataset_pipeline.make_dataset_pipeline(input_file, output_folder,label_map)
    print(inputs_file,output_folder)
    parquet_path = Path(output_folder) / f"{config.DATASET_OUTPUT_NAME}.parquet"
    jsonl_path = Path(output_folder) / f"{config.DATASET_OUTPUT_NAME}.jsonl"


    convert_jsonl_to_parquet.convert_jsonl_to_parquet(jsonl_path,parquet_path)
    analyze_label_dataset.analyze_k_stability(parquet_path)

    binary_parquet_path = make_k_binary.make_k_binary(parquet_path,threshold=config.BINARY_THRESHOLD)
    cont_k_dir = Path(f"{output_folder}\\datasets_out_split_continuous_k")
    binary_k_dir = Path(f"{output_folder}\\datasets_out_split_binary_k")
    train_cont_k_path,val_cont_k_path,test_cont_k_path=split_dataset.split_dataset(parquet_path,cont_k_dir)
    train_binar_k_path,val_binar_path_k,test_binar_k_path = split_dataset.split_dataset(binary_parquet_path,binary_k_dir)
    binary_val_paths.append(val_binar_path_k)
    cont_val_paths.append(val_cont_k_path)
    binary_train_paths.append(train_binar_k_path)
    cont_train_paths.append(train_cont_k_path)
    binary_test_paths.append(test_binar_k_path)
    cont_test_paths.append(test_cont_k_path)

for train_binar_k_path,train_cont_k_path in zip(binary_train_paths,cont_train_paths):
    cont_k_dir = Path(train_cont_k_path).parent
    binary_k_dir = Path(train_binar_k_path).parent
    predictors_dir_cont_k = Path("src/predictors_cont")

    predictors_dir_binary_k = Path("src/predictors_binary")

    predictions_dir_cont_k = Path(cont_k_dir)/"predictions"
    predictions_dir_cont_k.mkdir(parents=True,exist_ok=True)

    predictions_dir_binary_k = Path(binary_k_dir)/"predictions"
    predictions_dir_binary_k.mkdir(parents=True,exist_ok=True)

    train_predict_analyze_pipe.train_predict_analyze_pipe(
        train_cont_k_path, cont_val_paths,cont_test_paths, predictions_dir_cont_k,predictors_dir_cont_k,binary=False
    )
    train_predict_analyze_pipe.train_predict_analyze_pipe(
        train_binar_k_path, binary_val_paths,binary_test_paths, predictions_dir_binary_k,predictors_dir_binary_k,binary=True
    )

    
    collect_metrics.collect_metrics(predictions_dir_cont_k)
    collect_metrics.collect_metrics(predictions_dir_binary_k)