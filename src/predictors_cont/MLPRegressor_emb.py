import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sentence_transformers import SentenceTransformer
from pathlib import Path

def train_predict(train_path: Path, val_paths: list[Path], test_paths: list[Path]):
    # 1. Загрузка модели эмбеддингов
    print("Loading embedding model...")
    model_emb = SentenceTransformer('all-MiniLM-L6-v2')

    # 2. Загрузка данных
    train_df = pd.read_parquet(train_path)
    vals = [pd.read_parquet(val_path) for val_path in val_paths]
    tests = [pd.read_parquet(test_path) for test_path in test_paths]

    # 3. Создание эмбеддингов
    print("Creating embeddings for Train...")
    X_train = model_emb.encode(
        (train_df["prompt"] + " " + train_df["answer"]).tolist(),
        show_progress_bar=True
    )
    y_train = train_df["k_over_N"].values

    print("Creating embeddings for Val...")
    X_vals = [
        model_emb.encode(
            (val["prompt"] + " " + val["answer"]).tolist(),
            show_progress_bar=True
        )
        for val in vals
    ]

    print("Creating embeddings for Test...")
    X_tests = [
        model_emb.encode(
            (test["prompt"] + " " + test["answer"]).tolist(),
            show_progress_bar=True
        )
        for test in tests
    ]

    # 4. Обучение MLP
    model = MLPRegressor(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1
    )

    print("Training MLP...")
    model.fit(X_train, y_train)

    # 5. Предсказание
    train_preds = model.predict(X_train)
    vals_preds = [model.predict(X_val) for X_val in X_vals]
    tests_preds = [model.predict(X_test) for X_test in X_tests]

    return train_preds, vals_preds, tests_preds