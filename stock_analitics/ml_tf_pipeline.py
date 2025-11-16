"""
ml_tf_pipeline.py
Pipeline minimal con TensorFlow para clasificación/regresión sobre retornos futuros.
Uso (desde la carpeta `stock_analitics`):
    python ml_tf_pipeline.py --task classification --train_end 2024-12-31 --epochs 30

El script:
- carga series de precio desde `prices.csv` o genera datos de ejemplo
- crea features basadas en retornos, lags y rolling stats
- crea target para horizonte dado
- construye un `tf.data.Dataset`, normaliza con `Normalization` y entrena una red densa
- guarda el modelo en `models_tf/` y los resultados en `artifacts_tf/`
"""
from __future__ import annotations
import argparse
from pathlib import Path
from datetime import datetime
import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_prices(path: str | None = None) -> pd.Series:
    p = Path(path) if path else Path.cwd()
    candidates = [p / 'prices.csv', p / 'precios.csv']
    for c in candidates:
        if c.exists():
            df = pd.read_csv(c, parse_dates=[0], index_col=0)
            if 'close' in df.columns:
                return df['close'].sort_index()
            num_cols = df.select_dtypes(include='number').columns
            if len(num_cols) >= 1:
                return df[num_cols[0]].sort_index()
    # Fallback synthetic data
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates, name='close')


def create_features(price: pd.Series, lags=(1, 2, 3, 5, 10), windows=(5, 10, 20)) -> pd.DataFrame:
    df = pd.DataFrame({'close': price})
    df['return'] = df['close'].pct_change()
    for l in lags:
        df[f'return_lag_{l}'] = df['return'].shift(l)
    for w in windows:
        df[f'roll_mean_{w}'] = df['return'].rolling(w).mean()
        df[f'roll_std_{w}'] = df['return'].rolling(w).std()
    df['momentum_10'] = df['close'] / df['close'].shift(10) - 1
    # =====================
    # Medias móviles solicitadas
    # =====================
    # EMA 54
    df['ema_54'] = df['close'].ewm(span=54, adjust=False).mean()

    # SMA 400
    df['sma_400'] = df['close'].rolling(window=400, min_periods=1).mean()

    # LWMA (Linear Weighted Moving Average) helper
    def lwma(series: pd.Series, window: int) -> pd.Series:
        # rolling.apply will pass arrays shorter than `window` at the start
        # so create dynamic weights matching the current array length
        def _wma(x):
            m = len(x)
            if m == 0:
                return np.nan
            weights = np.arange(1, m + 1)
            return float(np.dot(x, weights) / weights.sum())
        return series.rolling(window, min_periods=1).apply(_wma, raw=True)

    # LWMA 144
    df['lwma_144'] = lwma(df['close'], 144)

    # LMWA 14 (alias a LWMA 14)
    df['lmwa_14'] = lwma(df['close'], 14)

    df = df.dropna()
    return df


def create_target(df: pd.DataFrame, horizon: int = 1, task: str = 'classification', threshold: float = 0.0):
    future_return = df['close'].pct_change(periods=horizon).shift(-horizon)
    if task == 'classification':
        return (future_return > threshold).astype(int)
    else:
        return future_return


def time_train_test_split(X: pd.DataFrame, y: pd.Series, train_end: str):
    train_end_dt = pd.to_datetime(train_end)
    train_mask = X.index <= train_end_dt
    X_train = X.loc[train_mask]
    X_test = X.loc[~train_mask]
    y_train = y.loc[X_train.index]
    y_test = y.loc[X_test.index]
    return X_train, X_test, y_train, y_test


def df_to_tf_dataset(X: pd.DataFrame, y: pd.Series, batch_size=32, shuffle=False):
    x = X.to_numpy(dtype='float32')
    yv = y.to_numpy()
    if yv.dtype == 'int64' or yv.dtype == 'int32':
        yv = yv.astype('float32')
    ds = tf.data.Dataset.from_tensor_slices((x, yv))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(input_shape: int, task='classification'):
    inputs = layers.Input(shape=(input_shape,))
    x = layers.Normalization()(inputs)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    if task == 'classification':
        outputs = layers.Dense(1, activation='sigmoid')(x)
        model = models.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    else:
        outputs = layers.Dense(1, activation='linear')(x)
        model = models.Model(inputs, outputs)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def evaluate_classification(y_true, y_pred_probs, threshold=0.5):
    y_pred = (y_pred_probs >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {'accuracy': float(acc), 'precision': float(prec), 'recall': float(rec), 'f1': float(f1)}


def main(args):
    prices = load_prices(args.data_path)
    df = create_features(prices)
    target = create_target(df, horizon=args.horizon, task=args.task, threshold=args.threshold)

    common_idx = df.index.intersection(target.index)
    X = df.loc[common_idx].drop(columns=['close', 'return'])
    y = target.loc[common_idx]

    X_train, X_test, y_train, y_test = time_train_test_split(X, y, args.train_end)

    if len(X_train) == 0 or len(X_test) == 0:
        raise SystemExit('Split de entrenamiento/validación inválido: revisa --train_end y los datos disponibles.')

    # Normalization layer needs to adapt on training data
    normalizer = layers.Normalization()
    normalizer.adapt(X_train.to_numpy(dtype='float32'))

    # Create tf datasets
    batch = args.batch_size
    ds_train = df_to_tf_dataset(X_train, y_train, batch_size=batch, shuffle=True)
    ds_val = df_to_tf_dataset(X_test, y_test, batch_size=batch, shuffle=False)

    model = build_model(input_shape=X_train.shape[1], task=args.task)

    # Replace the first layer normalization with the adapted one
    # (Keras functional model: find the Normalization layer and set weights)
    for layer in model.layers:
        if isinstance(layer, layers.Normalization):
            layer.set_weights(normalizer.get_weights())
            break

    cb = [callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)]

    history = model.fit(ds_train, validation_data=ds_val, epochs=args.epochs, callbacks=cb, verbose=2)

    out_dir = Path('artifacts_tf')
    out_dir.mkdir(exist_ok=True)

    # Evaluate
    results = {}
    if args.task == 'classification':
        probs = model.predict(ds_val).ravel()
        y_true = y_test.to_numpy()
        metrics = evaluate_classification(y_true, probs, threshold=args.threshold)
        results.update(metrics)
    else:
        preds = model.predict(ds_val).ravel()
        y_true = y_test.to_numpy()
        mae = float(np.mean(np.abs(preds - y_true)))
        rmse = float(np.sqrt(np.mean((preds - y_true) ** 2)))
        results.update({'mae': mae, 'rmse': rmse})

    # Save model and metrics
    model_dir = Path('models_tf')
    model_dir.mkdir(exist_ok=True)
    # Guardar en formato nativo Keras (.keras) para evitar errores de extensión
    model_path = model_dir / f'model_{args.task}.keras'
    model.save(str(model_path), include_optimizer=False)

    (out_dir / 'metrics.json').write_text(json.dumps(results, indent=2))
    (out_dir / 'history.json').write_text(json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}))

    print('Saved model to', model_path)
    print('Metrics:')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default=None)
    parser.add_argument('--task', type=str, choices=['classification', 'regression'], default='classification')
    parser.add_argument('--train_end', type=str, default='2024-12-31')
    parser.add_argument('--horizon', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=0.0)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    main(args)
