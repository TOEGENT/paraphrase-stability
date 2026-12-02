import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path

def train_predict(train_path: Path, val_paths: list[Path]):
    # 1. Загрузка
    train_df = pd.read_parquet(train_path)
    vals = [pd.read_parquet(val_path) for val_path in val_paths]

    # 2. Бинарный таргет
    y_train = train_df["k_over_N"].values.astype(int)

    # 3. Векторизация
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(train_df["prompt"] + " " + train_df["answer"])

    X_vals = [
        vectorizer.transform(val["prompt"] + " " + val["answer"])
        for val in vals
    ]

    # 4. Обучение DummyClassifier
    model = DummyClassifier(strategy='most_frequent')
    model.fit(X_train, y_train)

    # 5. Предсказание
    train_preds = model.predict(X_train)
    vals_preds = [model.predict(X_val) for X_val in X_vals]

    return train_preds, vals_preds