import pandas as pd
import numpy as np
from xgboost import XGBClassifier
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

    # 4. Бинарный таргет
    y_train = train_df["k_over_N"].values.astype(int)

    # 5. Компенсация дисбаланса классов
    pos = y_train.sum()
    neg = len(y_train) - pos
    spw = neg / pos if pos > 0 else 1.0

    # 6. Обучение XGBoost Classifier
    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        objective='binary:logistic',
        eval_metric='auc',
        random_state=42,
        verbosity=0,
        scale_pos_weight=spw
    )

    model.fit(X_train, y_train, verbose=False)

    # 7. Предсказание
    train_preds = model.predict_proba(X_train)[:,1]

    vals_preds = [model.predict_proba(X_val)[:,1] for X_val in X_vals]

    tests_preds = [model.predict_proba(X_test)[:,1] for X_test in X_tests]

    return train_preds, vals_preds, tests_preds