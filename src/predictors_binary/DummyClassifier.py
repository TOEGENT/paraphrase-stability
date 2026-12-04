import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
from xgboost import XGBClassifier
from pathlib import Path


def train_predict(train_path: Path, val_paths: list[Path], test_paths: list[Path]):
    # 1. Загрузка
    train_df = pd.read_parquet(train_path)
    vals = [pd.read_parquet(val_path) for val_path in val_paths]
    tests = [pd.read_parquet(test_path) for test_path in test_paths]

    # 2. Бинарный таргет
    y_train = train_df["k_over_N"].values.astype(int)

    # 3. Векторизация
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

    # 4. Обучение DummyClassifier
    model = DummyClassifier(strategy='most_frequent')
    model.fit(X_train, y_train)

    # 5. Предсказание
    train_preds = model.predict_proba(X_train)[:,1]
    vals_preds = [model.predict_proba(X_val)[:,1] for X_val in X_vals]
    tests_preds = [model.predict_proba(X_test)[:,1] for X_test in X_tests]

    return train_preds, vals_preds, tests_preds