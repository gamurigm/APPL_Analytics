"""run_comparison.py

Run many trials comparing rule_agent strategy vs simple baselines.
Outputs a CSV with per-trial metrics and a summary printed to stdout.

Usage:
    python run_comparison.py --n-trials 100 --seed 42 --out results.csv

"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import json
from typing import List
import os

from rule_agent import run_agent, backtest_rules


def synthetic_prices(seed: int = 42, length: int = 365*2, start_price: float = 100.0) -> pd.Series:
    rng = np.random.RandomState(seed)
    # Geometric-like walk with trend noise
    returns = rng.randn(length) * 0.01
    prices = start_price * np.cumprod(1 + returns)
    dates = pd.date_range('2020-01-01', periods=length, freq='D')
    return pd.Series(prices, index=dates, name='close')


def buy_and_hold_metrics(price_series: pd.Series) -> dict:
    start = float(price_series.iloc[0])
    end = float(price_series.iloc[-1])
    ret = end / start - 1.0
    # approximate daily returns
    dr = price_series.pct_change().fillna(0)
    vol = float(dr.std() * np.sqrt(252))
    return {'total_pnl': float(end - start), 'return_pct': float(ret * 100), 'volatility_ann': vol}


def trial(seed: int, length: int, agent_kwargs: dict) -> dict:
    ps = synthetic_prices(seed=seed, length=length)
    # Agent: run rule_agent with n_positions=5 across the whole series
    try:
        df_agent, pnl_cum, metrics_agent = run_agent(ps, start_idx=0, end_idx=None, n_positions=5, seed=seed, **agent_kwargs)
    except Exception as e:
        metrics_agent = {'total_pnl': float('nan'), 'num_trades': 0}
    # Baseline: buy and hold
    baseline = buy_and_hold_metrics(ps)

    out = {
        'seed': int(seed),
        'agent_total_pnl': float(metrics_agent.get('total_pnl', float('nan'))),
        'agent_num_trades': int(metrics_agent.get('num_trades', 0)),
        'baseline_total_pnl': float(baseline['total_pnl']),
        'baseline_return_pct': float(baseline['return_pct']),
        'baseline_vol': float(baseline['volatility_ann'])
    }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-trials', type=int, default=50)
    p.add_argument('--length', type=int, default=365)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', type=str, default='comparison_results.csv')
    p.add_argument('--price-file', type=str, default=None, help='Optional CSV file with columns [date, close] to use instead of synthetic prices')
    p.add_argument('--trend-filter', action='store_true', default=False, help='Enable trend_filter when running agent')
    args = p.parse_args()

    results: List[dict] = []
    base_seed = int(args.seed)
    agent_kwargs = {}
    if args.trend_filter:
        agent_kwargs['trend_filter'] = True

    # If a price file is provided, run trials using sliding windows from that series
    if args.price_file:
        try:
            df_prices = pd.read_csv(args.price_file, parse_dates=True)
            # accept 'date' + 'close' or index + 'close'
            if 'date' in df_prices.columns:
                df_prices = df_prices.set_index('date')
            price_series = df_prices['close'].astype(float)
        except Exception as e:
            print(f'Error loading price file: {e}. Falling back to synthetic prices.')
            price_series = None

        if price_series is not None:
            # create trials by sampling different start indices on the provided series
            L = len(price_series)
            window = int(min(args.length, L))
            max_starts = max(1, L - window)
            starts = list(range(0, max_starts, max(1, max_starts // args.n_trials)))[:args.n_trials]
            for st in starts:
                ps_window = price_series.iloc[st:st+window]
                # write a small helper to run agent on provided series
                try:
                    df_agent, pnl_cum, metrics_agent = run_agent(ps_window, start_idx=0, end_idx=None, n_positions=5, seed=args.seed, **agent_kwargs)
                except Exception:
                    metrics_agent = {'total_pnl': float('nan'), 'num_trades': 0}

                baseline = buy_and_hold_metrics(ps_window)
                out = {
                    'seed': int(args.seed + st),
                    'agent_total_pnl': float(metrics_agent.get('total_pnl', float('nan'))),
                    'agent_num_trades': int(metrics_agent.get('num_trades', 0)),
                    'baseline_total_pnl': float(baseline['total_pnl']),
                    'baseline_return_pct': float(baseline['return_pct']),
                    'baseline_vol': float(baseline['volatility_ann'])
                }
                results.append(out)
        else:
            # fallback to synthetic if loading failed
            for i in range(args.n_trials):
                s = base_seed + i
                rec = trial(s, args.length, agent_kwargs)
                results.append(rec)
    else:
        for i in range(args.n_trials):
            s = base_seed + i
            rec = trial(s, args.length, agent_kwargs)
            results.append(rec)

    df = pd.DataFrame(results)
    # Ensure output directory exists before saving
    try:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        df.to_csv(args.out, index=False)
    except Exception as e:
        print(f"Error saving results to '{args.out}': {e}")
        raise

    # summary
    mean_agent = df['agent_total_pnl'].mean()
    mean_base = df['baseline_total_pnl'].mean()
    wins_agent = (df['agent_total_pnl'] > df['baseline_total_pnl']).mean()
    summary = {
        'n_trials': int(len(df)),
        'mean_agent_total_pnl': float(mean_agent),
        'mean_baseline_total_pnl': float(mean_base),
        'agent_beats_baseline_fraction': float(wins_agent)
    }
    print('Comparison finished. Summary:')
    print(json.dumps(summary, indent=2))
    print(f'Results saved to: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
