import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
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

    # 4. Обучение Logistic Regression
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)

    # 5. Предсказание
    train_preds = model.predict(X_train)
    train_proba = model.predict_proba(X_train)[:, 1]

    vals_preds = [model.predict(X_val) for X_val in X_vals]
    vals_proba = [model.predict_proba(X_val)[:, 1] for X_val in X_vals]

    tests_preds = [model.predict(X_test) for X_test in X_tests]
    tests_proba = [model.predict_proba(X_test)[:, 1] for X_test in X_tests]

    return train_preds, vals_preds, tests_preds