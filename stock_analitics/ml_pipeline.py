"""
ml_pipeline.py
Script para preparar datos de precios, generar features, entrenar y evaluar un modelo ML básico.
Uso (desde la carpeta `stock_analitics`):
    python ml_pipeline.py --task classification --train_end 2024-12-31

El script intenta leer `prices.csv` (o `precios.csv`) si existe; si no, genera datos de ejemplo.
Guarda el modelo en `models/` y resultados en `artifacts/`.
"""
from __future__ import annotations
import os
import argparse
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import joblib


def load_prices(path: str | None = None) -> pd.Series:
    # Buscar archivos comunes
    p = Path(path) if path else Path.cwd()
    candidates = [p / 'prices.csv', p / 'precios.csv']
    for c in candidates:
        if c.exists():
            df = pd.read_csv(c, parse_dates=[0], index_col=0)
            if 'close' in df.columns:
                return df['close'].sort_index()
            # si solo hay una columna numérica, asumirla
            num_cols = df.select_dtypes(include='number').columns
            if len(num_cols) >= 1:
                return df[num_cols[0]].sort_index()
    # Fallback: generar serie de ejemplo (igual que en sim.py)
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates, name='close')


def create_features(price: pd.Series, lags=(1,2,3,5,10), windows=(5,10,20)) -> pd.DataFrame:
    df = pd.DataFrame({'close': price})
    df['return'] = df['close'].pct_change()
    for l in lags:
        df[f'return_lag_{l}'] = df['return'].shift(l)
    for w in windows:
        df[f'roll_mean_{w}'] = df['close'].pct_change().rolling(w).mean()
        df[f'roll_std_{w}'] = df['close'].pct_change().rolling(w).std()
    # momentum
    df['momentum_10'] = df['close'] / df['close'].shift(10) - 1
    df = df.dropna()
    return df


def create_target(df: pd.DataFrame, horizon: int = 1, task: str = 'classification', threshold: float = 0.0) -> pd.Series:
    future_return = df['close'].pct_change(periods=horizon).shift(-horizon)
    if task == 'classification':
        return (future_return > threshold).astype(int)
    else:
        return future_return


def time_train_test_split(X: pd.DataFrame, y: pd.Series, train_end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train_end_dt = pd.to_datetime(train_end)
    train_mask = X.index <= train_end_dt
    X_train = X.loc[train_mask]
    X_test = X.loc[~train_mask]
    y_train = y.loc[X_train.index]
    y_test = y.loc[X_test.index]
    return X_train, X_test, y_train, y_test


def train_and_evaluate(X_train, y_train, X_test, y_test, task='classification'):
    if task == 'classification':
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        metrics = {
            'accuracy': accuracy_score(y_test, preds),
            'precision': precision_score(y_test, preds, zero_division=0),
            'recall': recall_score(y_test, preds, zero_division=0),
            'f1': f1_score(y_test, preds, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, preds).tolist()
        }
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = {
            'mae': mean_absolute_error(y_test, preds),
            'rmse': mean_squared_error(y_test, preds, squared=False)
        }
        probs = None
    return model, preds, probs, metrics


def save_artifacts(model, metrics: dict, out_dir: str, model_name: str = 'model.joblib'):
    os.makedirs(out_dir, exist_ok=True)
    model_path = Path(out_dir) / model_name
    joblib.dump(model, model_path)
    (Path(out_dir) / 'metrics.txt').write_text(str(metrics))
    return model_path


def main(args):
    prices = load_prices(args.data_path)
    df_features = create_features(prices)
    target = create_target(df_features, horizon=args.horizon, task=args.task, threshold=args.threshold)

    # Align
    common_idx = df_features.index.intersection(target.index)
    X = df_features.loc[common_idx].drop(columns=['close', 'return'])
    y = target.loc[common_idx]

    X_train, X_test, y_train, y_test = time_train_test_split(X, y, args.train_end)

    if len(X_train) == 0 or len(X_test) == 0:
        raise SystemExit('Split de entrenamiento/validación inválido: revisa --train_end y los datos disponibles.')

    model, preds, probs, metrics = train_and_evaluate(X_train, y_train, X_test, y_test, task=args.task)

    out_dir = Path('artifacts')
    model_path = save_artifacts(model, metrics, out_dir, model_name=f'model_{args.task}.joblib')

    print('Model saved to:', model_path)
    print('Metrics:')
    for k, v in metrics.items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ML pipeline for price data')
    parser.add_argument('--data_path', type=str, default=None, help='Path to folder containing prices.csv (optional)')
    parser.add_argument('--task', type=str, default='classification', choices=['classification','regression'])
    parser.add_argument('--train_end', type=str, default='2024-12-31', help='Last date (inclusive) to use for training, YYYY-MM-DD')
    parser.add_argument('--horizon', type=int, default=1, help='Prediction horizon in days')
    parser.add_argument('--threshold', type=float, default=0.0, help='Threshold for binary classification on future return')
    args = parser.parse_args()
    main(args)
