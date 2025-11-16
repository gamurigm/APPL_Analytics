"""Optimize rule-agent parameters using a TensorFlow model.

Approach:
- Build a dataset by sliding a window over the price series.
- For each window compute simple market features (volatility, trend, MACD stats, ATR proxy).
- For a pre-defined grid of parameter combinations (stop_buffer_pct, min_hold, max_hold)
  evaluate the agent via `generate_trades_from_signals` and record `agent_total_pnl`.
- Label each window with the index of the best-performing parameter combination.
- Train a TensorFlow classifier that, given the window features, predicts the best config.
- Provide an `infer_best_params` function to get recommended params for a new window.

Notes:
- Training can be slow depending on grid size and number of windows; adjust accordingly.
- Requires TensorFlow, pandas, numpy. The repo contains `ml_tf_pipeline.py` as a reference.

Usage examples (from repo root):
    python -m venv .venv
    .\\.venv\\Scripts\\Activate.ps1
    pip install -r requirements.txt  # ensure tensorflow is installed
    python stock_analitics/optimize_params_tf.py --train --epochs 20
    python -c "from stock_analitics.optimize_params_tf import infer_best_params;\
print(infer_best_params(...))"
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import os
import json

# tensorflow imports localized to avoid import-time errors when TF not installed
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
except Exception:
    tf = None

def get_rule_agent():
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    import rule_agent
    return rule_agent


def load_price_series() -> pd.Series:
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    rs = np.random.RandomState(42)
    prices = 100 + np.cumsum(rs.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates, name='close')


def compute_features(price_window: pd.Series) -> dict:
    df = pd.DataFrame({'close': price_window})
    df['ret'] = df['close'].pct_change().fillna(0)
    features = {}
    features['mean_ret'] = float(df['ret'].mean())
    features['std_ret'] = float(df['ret'].std())
    features['max_drawdown'] = float((df['close'].cummax() - df['close']).max())
    # ATR proxy: mean absolute diff
    features['atr14'] = float(df['close'].diff().abs().rolling(14, min_periods=1).mean().iloc[-1])
    # MACD stats
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_diff = macd - macd_signal
    features['macd_mean'] = float(macd.mean())
    features['macd_std'] = float(macd.std())
    features['macd_diff_mean'] = float(macd_diff.mean())
    features['macd_cross_count'] = int(((np.sign(macd_diff) - np.sign(macd_diff.shift(1))).abs() > 0).sum())
    # Relative to long-term SMA400
    sma400 = df['close'].rolling(window=min(400, len(df)), min_periods=1).mean()
    features['price_vs_sma400'] = float(df['close'].iloc[-1] / sma400.iloc[-1] if sma400.iloc[-1] != 0 else 1.0)
    return features


def build_dataset(price_series: pd.Series, window_days: int = 180, step: int = 30, grid=None, quick: bool = False):
    if grid is None:
        if quick:
            stop_values = [0.0, 0.005]
            hold_pairs = [(1, 10), (1, 30)]
        else:
            stop_values = [0.0, 0.001, 0.005, 0.01, 0.02]
            hold_pairs = [(1, 10), (1, 30), (1, 60)]
        grid = []
        for s in stop_values:
            for mi, ma in hold_pairs:
                grid.append({'stop_buffer_pct': s, 'min_hold': mi, 'max_hold': ma})
    X = []
    y = []
    meta = []
    dates = price_series.index
    # limit windows when quick mode to speed up
    max_start = len(dates) - window_days
    if quick:
        step = max(step, window_days)  # only one window
    for start in range(0, max_start, step):
        window = price_series.iloc[start:start + window_days]
        features = compute_features(window)
        # evaluate grid
        scores = []
        ra = get_rule_agent()
        rules_df = ra.apply_rules(window)
        for cfg in grid:
            trades_df, _, metrics = ra.generate_trades_from_signals(
                rules_df, n_positions=30, min_hold=int(cfg['min_hold']), max_hold=int(cfg['max_hold']), seed=42, stop_buffer_pct=float(cfg['stop_buffer_pct'])
            )
            # use sum of pnl as score
            score = float(trades_df['pnl'].sum()) if not trades_df.empty else 0.0
            scores.append(score)
        best_idx = int(np.argmax(scores))
        X.append(list(features.values()))
        y.append(best_idx)
        meta.append({'start_date': window.index[0], 'best_score': float(np.max(scores)), 'scores': scores})
    feature_names = list(compute_features(price_series.iloc[:window_days]).keys())
    return np.array(X, dtype='float32'), np.array(y, dtype='int32'), feature_names, grid, pd.DataFrame(meta)


def build_model(input_dim: int, num_classes: int):
    if tf is None:
        raise RuntimeError('TensorFlow is not available in this environment')
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Normalization()(inputs)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def train_and_save(price_series: pd.Series, out_dir: str = 'models_tf', epochs: int = 20, quick: bool = False):
    X, y, feature_names, grid, meta_df = build_dataset(price_series, quick=quick)
    num_classes = len(grid)
    model = build_model(X.shape[1], num_classes)
    # adapt normalization on training data
    for layer in model.layers:
        if isinstance(layer, layers.Normalization):
            layer.adapt(X)
            break
    model.fit(X, y, epochs=epochs, batch_size=8, validation_split=0.2, verbose=2)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model_path = Path(out_dir) / 'opt_params.keras'
    model.save(str(model_path), include_optimizer=False)
    # save grid and features
    (Path(out_dir) / 'feature_names.json').write_text(json.dumps(feature_names))
    (Path(out_dir) / 'grid.json').write_text(json.dumps(grid))
    (Path(out_dir) / 'meta.csv').write_text(meta_df.to_csv(index=False))
    print('Saved model to', model_path)
    return model_path


def infer_best_params(price_series: pd.Series, model_path: str | Path = 'models_tf/opt_params.keras', window_days: int = 180):
    if tf is None:
        raise RuntimeError('TensorFlow is not available')
    model = models.load_model(str(model_path))
    # load grid
    grid = json.loads(Path('models_tf/grid.json').read_text())
    # compute features for the latest window
    window = price_series.iloc[-window_days:]
    features = compute_features(window)
    X = np.array([list(features.values())], dtype='float32')
    probs = model.predict(X)[0]
    best_idx = int(np.argmax(probs))
    best_cfg = grid[best_idx]
    return best_cfg, probs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--out', type=str, default='models_tf')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    prices = load_price_series()
    if args.train:
        train_and_save(prices, out_dir=args.out, epochs=args.epochs, quick=args.quick)
    else:
        try:
            cfg, probs = infer_best_params(prices)
            print('Recommended config:', cfg)
        except Exception as e:
            print('Error during inference:', e)