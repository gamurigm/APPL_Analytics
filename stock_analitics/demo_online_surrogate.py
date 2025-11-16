"""demo_online_surrogate.py

Demo de uso para `online_surrogate.OnlineSurrogate`.

Uso:
    . .\.venv\Scripts\Activate.ps1
    python demo_online_surrogate.py --seed 42 --pool-size 32 --horizon 5 --out surrogate_log.csv

El script:
- genera o carga una serie de precios (simulada por defecto)
- construye un pool de parámetros (grid aleatorio reproducible)
- corre un loop walk-forward; en cada paso selecciona una configuración mediante el surrogate,
  ejecuta `rule_agent.run_agent` con esos parámetros y actualiza el surrogate con la recompensa observada.
- guarda un CSV con las experiencias (state, params, reward)
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import json
import os
from typing import List, Dict

from online_surrogate import OnlineSurrogate, params_to_vector
import rule_agent


def synthetic_prices(seed: int = 42, start='2024-01-01', end='2025-12-31') -> pd.Series:
    dates = pd.date_range(start, end, freq='D')
    rng = np.random.RandomState(seed)
    prices = 100 + np.cumsum(rng.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates, name='close')


def build_ma_df(price_series: pd.Series) -> pd.DataFrame:
    def lwma(series: pd.Series, window: int) -> pd.Series:
        def _wma(x):
            m = len(x)
            if m == 0:
                return np.nan
            weights = np.arange(1, m + 1)
            return float(np.dot(x, weights) / weights.sum())
        return series.rolling(window, min_periods=1).apply(_wma, raw=True)

    ma_df = pd.DataFrame({'close': price_series})
    ma_df['ema_54'] = ma_df['close'].ewm(span=54, adjust=False).mean()
    ma_df['lwma_144'] = lwma(ma_df['close'], 144)
    ma_df['lmwa_14'] = lwma(ma_df['close'], 14)
    ma_df['sma_7'] = ma_df['close'].rolling(window=7, min_periods=1).mean()
    ma_df['ema_12'] = ma_df['close'].ewm(span=12, adjust=False).mean()
    ma_df['ema_26'] = ma_df['close'].ewm(span=26, adjust=False).mean()
    ma_df['macd'] = ma_df['ema_12'] - ma_df['ema_26']
    ma_df['macd_signal'] = ma_df['macd'].ewm(span=9, adjust=False).mean()
    ma_df['macd_hist'] = ma_df['macd'] - ma_df['macd_signal']
    return ma_df


def compute_state(ma_df: pd.DataFrame, idx: int) -> np.ndarray:
    srow = ma_df.iloc[idx]
    macd_hist = float(srow.get('macd_hist', 0.0))
    ema54_slope = float((srow.get('ema_54', 0.0) - ma_df['ema_54'].shift(3).iloc[idx]) / (ma_df['ema_54'].shift(3).iloc[idx] if ma_df['ema_54'].shift(3).iloc[idx] != 0 else 1)) if 'ema_54' in ma_df.columns else 0.0
    lwma144_slope = float((srow.get('lwma_144', 0.0) - ma_df['lwma_144'].shift(5).iloc[idx]) / (ma_df['lwma_144'].shift(5).iloc[idx] if ma_df['lwma_144'].shift(5).iloc[idx] != 0 else 1)) if 'lwma_144' in ma_df.columns else 0.0
    dist_lwma144 = float((srow.get('close', 0.0) - srow.get('lwma_144', 1.0)) / (srow.get('lwma_144', 1.0))) if 'lwma_144' in ma_df.columns else 0.0
    atr_14 = float(ma_df['close'].diff().abs().rolling(14, min_periods=1).mean().iloc[idx])
    price_mom_3 = float(ma_df['close'].pct_change(3).fillna(0).iloc[idx])
    return np.asarray([macd_hist, ema54_slope, lwma144_slope, dist_lwma144, atr_14, price_mom_3], dtype=np.float32)


def make_params_pool(pool_size: int, seed: int, max_hold_days: int = 60) -> List[Dict]:
    """Build a structured parameter grid and sample up to pool_size deterministically.

    The grid covers int ranges for hold days and linspaces for continuous params.
    """
    import itertools
    rng = np.random.RandomState(seed)
    min_hold_vals = list(range(1, 6))
    max_hold_vals = list(range(6, max(12, int(max_hold_days)) + 1, max(1, int((max_hold_days)//6))))
    stop_buffer_vals = list(np.linspace(0.0, 0.02, 5))
    atr_mult_vals = list(np.linspace(0.5, 3.0, 5))
    rr_vals = list(np.linspace(1.0, 3.0, 5))
    macd_vals = list(np.linspace(0.1, 0.8, 6))
    sma_vals = list(np.linspace(0.0, 0.05, 6))

    full_grid = []
    for (mh, Mh, sb, am, rr, mc, sm) in itertools.product(min_hold_vals, max_hold_vals, stop_buffer_vals, atr_mult_vals, rr_vals, macd_vals, sma_vals):
        if Mh <= mh:
            continue
        cfg = {
            'min_hold': int(mh),
            'max_hold': int(Mh),
            'stop_buffer_pct': float(sb),
            'atr_multiplier': float(am),
            'risk_reward_ratio': float(rr),
            'macd_thr_factor': float(mc),
            'sma_proximity': float(sm)
        }
        full_grid.append(cfg)

    if len(full_grid) > pool_size:
        idxs = rng.choice(len(full_grid), size=pool_size, replace=False)
        pool = [full_grid[i] for i in idxs]
    else:
        pool = full_grid
    return pool


def run_demo(price_series: pd.Series, pool_size: int = 32, horizon: int = 5, seed: int = 42, out: str = 'surrogate_log.csv', trainable: bool = True):
    ma_df = build_ma_df(price_series)
    dates = price_series.index

    param_names = ['min_hold','max_hold','stop_buffer_pct','atr_multiplier','risk_reward_ratio','macd_thr_factor','sma_proximity']
    # By default surrogate is trainable; set trainable=False to disable recalibration
    surrogate = OnlineSurrogate(param_names=param_names, state_dim=6, hidden=(64,32), lr=1e-3, trainable=trainable, **{'model_seed': seed})
    params_pool = make_params_pool(pool_size, seed, max_hold_days=60)

    experiences = []

    # walk-forward loop: for each decision point, select, run agent for that starting idx, update surrogate
    step = horizon
    for start_idx in range(0, len(dates) - horizon, step):
        try:
            state = compute_state(ma_df, start_idx)
        except Exception:
            continue

        chosen = surrogate.select(state, params_pool, strategy='argmax', epsilon=0.05)
        cfg = params_pool[int(chosen)]

        # Run the agent using chosen cfg on window starting at start_idx
        try:
            df_window, pnl_cum, metrics = rule_agent.run_agent(
                price_series,
                start_idx=start_idx,
                end_idx=None,
                seed=seed,
                n_positions=1,
                min_hold=int(cfg['min_hold']),
                max_hold=int(cfg['max_hold']),
                stop_buffer_pct=float(cfg['stop_buffer_pct']),
                use_atr_stop=True,
                atr_multiplier=float(cfg['atr_multiplier']),
                risk_reward_ratio=float(cfg['risk_reward_ratio']),
                macd_thr_factor=float(cfg['macd_thr_factor']),
                sma_proximity=float(cfg['sma_proximity'])
            )
        except Exception as e:
            print(f'Agent run failed at idx {start_idx}: {e}')
            continue

        # reward: prefer metrics['total_pnl'] if available
        reward = 0.0
        if isinstance(metrics, dict) and 'total_pnl' in metrics:
            reward = float(metrics['total_pnl'])
        elif isinstance(metrics, dict) and 'trades_df' in metrics:
            try:
                reward = float(metrics['trades_df']['pnl'].sum())
            except Exception:
                reward = 0.0

        pvec = params_to_vector(cfg, param_names)
        surrogate.update(state, pvec, reward, epochs=1)

        rec = {'start_idx': int(start_idx), 'start_date': str(dates[start_idx]), 'chosen_idx': int(chosen), 'reward': float(reward)}
        rec.update(cfg)
        experiences.append(rec)

    # Save experiences
    df_exp = pd.DataFrame(experiences)
    df_exp.to_csv(out, index=False)
    print(f'Done. Experiences saved to {out}. n={len(df_exp)}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pool-size', type=int, default=32)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--out', type=str, default='surrogate_log.csv')
    p.add_argument('--no-train', action='store_true', default=False, help='Disable surrogate online training (no recalibration)')
    args = p.parse_args()

    ps = synthetic_prices(seed=args.seed)
    run_demo(ps, pool_size=args.pool_size, horizon=args.horizon, seed=args.seed, out=args.out, trainable=(not args.no_train))


if __name__ == '__main__':
    main()
