import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from pathlib import Path

def train_predict(train_path: Path, val_paths: list[Path], test_paths: list[Path]):
    # 1. Загрузка
    train_df = pd.read_parquet(train_path)
    vals = [pd.read_parquet(val_path) for val_path in val_paths]
    tests = [pd.read_parquet(test_path) for test_path in test_paths]

    # 2. Векторизация
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(train_df["prompt"] + " " + train_df["answer"])

    X_vals = [
        vectorizer.transform(val["prompt"] + " " + val["answer"])
        for val in vals
    ]
    X_tests = [
        vectorizer.transform(test["prompt"] + " " + test["answer"])
        for test in tests
    ]

    # 3. Бинарный таргет
    y_train = train_df["k_over_N"].values.astype(int)

    # 4. Масштабирование
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)

    X_vals_scaled = [scaler.transform(X_val) for X_val in X_vals]
    X_tests_scaled = [scaler.transform(X_test) for X_test in X_tests]

    # 5. Обучение MLPClassifier
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10
    )

    model.fit(X_train_scaled, y_train)

    # 6. Предсказание
    train_preds = model.predict(X_train_scaled)
    train_proba = model.predict_proba(X_train_scaled)[:, 1]

    vals_preds = [model.predict(X_val_scaled) for X_val_scaled in X_vals_scaled]
    vals_proba = [model.predict_proba(X_val_scaled)[:, 1] for X_val_scaled in X_vals_scaled]

    tests_preds = [model.predict(X_test_scaled) for X_test_scaled in X_tests_scaled]
    tests_proba = [model.predict_proba(X_test_scaled)[:, 1] for X_test_scaled in X_tests_scaled]

    return train_preds, vals_preds, tests_preds