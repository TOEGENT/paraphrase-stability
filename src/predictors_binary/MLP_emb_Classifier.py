import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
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

    # 3. Бинарный таргет
    y_train = train_df["k_over_N"].values.astype(int)

    # 4. Эмбеддинги
    print("Creating embeddings for Train...")
    X_train = model_emb.encode(
        (train_df["prompt"] + " " + train_df["answer"]).tolist(),
        show_progress_bar=True
    )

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

    # 5. Масштабирование
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    X_vals_scaled = [scaler.transform(X_val) for X_val in X_vals]
    X_tests_scaled = [scaler.transform(X_test) for X_test in X_tests]

    # 6. Обучение MLPClassifier
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
    )

    print("Training MLP...")
    model.fit(X_train_scaled, y_train)

    # 7. Предсказание
    train_preds = model.predict_proba(X_train_scaled)[:,1]

    vals_preds = [model.predict_proba(X_val_scaled)[:,1] for X_val_scaled in X_vals_scaled]
    tests_preds = [model.predict_proba(X_test_scaled)[:,1] for X_test_scaled in X_tests_scaled]

    return train_preds, vals_preds, tests_preds