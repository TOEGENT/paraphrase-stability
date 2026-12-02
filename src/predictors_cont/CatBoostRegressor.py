
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from pathlib import Path

def train_predict(train_path: Path, val_paths: list[Path]):
    # 1. Загрузка
    train_df = pd.read_parquet(train_path)
    vals = [pd.read_parquet(val_path) for val_path in val_paths]
    
    
    # 2. Векторизация (CatBoost умеет и в текст, но с TF-IDF он работает стабильнее на старте)
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(train_df["prompt"] + " " + train_df["answer"])
    y_train = train_df["k_over_N"].values
    
    X_vals = [vectorizer.transform(val["prompt"] + " " + val["answer"]) for val in vals]
    
    # 3. Обучение CatBoost
    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function='MAE', # Сразу оптимизируем под нашу метрику!
        verbose=False,
        random_seed=42
    )
    
    # CatBoost умеет работать с разреженными матрицами scipy
    model.fit(X_train, y_train)
    
    # 4. Предсказание
    train_preds = model.predict(X_train)
    vals_preds = [model.predict(X_val) for X_val in X_vals]

    return train_preds,vals_preds
