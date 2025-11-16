"""Diagnostic script to compare rule agent vs random simulator.

Produces a small grid search over stop_buffer_pct and hold ranges and prints a summary
and saves a CSV with results.

Usage: import and call `run_diagnostics()` or run as script.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
import os

# import agent module (relative import)
import rule_agent


def load_price_series() -> pd.Series:
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    rs = np.random.RandomState(42)
    prices = 100 + np.cumsum(rs.randn(len(dates)) * 2)
    df = pd.DataFrame({'close': prices}, index=dates)
    return df['close']


def simulate_trades(price_series: pd.Series, start_idx: int, seed: int, n_pos: int, min_hold: int, max_hold: int) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    np.random.seed(seed)
    dates = price_series.index
    n = len(dates)
    trades = []
    for i in range(n_pos):
        entry_idx = np.random.randint(start_idx, max(start_idx + 1, n - max_hold))
        hold_days = np.random.randint(min_hold, max_hold + 1)
        exit_idx = min(entry_idx + hold_days, n - 1)
        entry_date = dates[entry_idx]
        exit_date = dates[exit_idx]
        entry_price = float(price_series.iloc[entry_idx])
        exit_price = float(price_series.iloc[exit_idx])
        direction = np.random.choice([1, -1])
        pnl = direction * (exit_price - entry_price)
        trades.append({
            'entry_date': entry_date,
            'exit_date': exit_date,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'direction_num': int(direction),
            'pnl': float(pnl),
            'hold_days': (exit_date - entry_date).days
        })
    trades_df = pd.DataFrame(trades).sort_values('entry_date').reset_index(drop=True)
    pnl_by_date = pd.Series(0.0, index=dates)
    for _, trade in trades_df.iterrows():
        pnl_by_date.loc[trade['exit_date']] += trade['pnl']
    realized_cum = pnl_by_date.cumsum()
    open_counts = pd.Series(0, index=dates)
    for _, trade in trades_df.iterrows():
        open_counts.loc[trade['entry_date']:trade['exit_date']] += 1
    return trades_df, realized_cum, open_counts


def calc_metrics(trades_df: pd.DataFrame) -> Dict[str, Any]:
    total_pnl = float(trades_df['pnl'].sum()) if len(trades_df) > 0 else 0.0
    num_trades = int(len(trades_df))
    win_rate = float((trades_df['pnl'] > 0).mean()) if num_trades > 0 else 0.0
    avg_trade = float(trades_df['pnl'].mean()) if num_trades > 0 else 0.0
    return {'total_pnl': total_pnl, 'num_trades': num_trades, 'win_rate': win_rate, 'avg_trade': avg_trade}


def run_single_experiment(price_series: pd.Series, start_idx: int, seed: int, n_positions: int,
                          min_hold: int, max_hold: int, stop_buffer_pct: float) -> Dict[str, Any]:
    # baseline simulation
    sim_trades, sim_cum, sim_open = simulate_trades(price_series, start_idx, seed, n_positions, min_hold, max_hold)
    sim_metrics = calc_metrics(sim_trades)

    # agent: apply rules then synthesize trades via generate_trades_from_signals
    price_slice = price_series.iloc[start_idx:]
    rules_df = rule_agent.apply_rules(price_slice)
    # call generator directly so we can pass stop_buffer_pct
    trades_df_agent, realized_cum_agent, agent_metrics = rule_agent.generate_trades_from_signals(
        rules_df, n_positions=n_positions, min_hold=min_hold, max_hold=max_hold, seed=seed, stop_buffer_pct=stop_buffer_pct
    )
    agent_metrics_calc = calc_metrics(trades_df_agent)

    return {
        'stop_buffer_pct': stop_buffer_pct,
        'min_hold': min_hold,
        'max_hold': max_hold,
        'sim_total_pnl': sim_metrics['total_pnl'],
        'sim_num_trades': sim_metrics['num_trades'],
        'sim_win_rate': sim_metrics['win_rate'],
        'agent_total_pnl': agent_metrics_calc['total_pnl'],
        'agent_num_trades': agent_metrics_calc['num_trades'],
        'agent_win_rate': agent_metrics_calc['win_rate']
    }


def run_diagnostics(output_csv: str = 'diagnostics_results.csv') -> pd.DataFrame:
    price_series = load_price_series()
    # choose start_idx at 2025-01-01 as UI does
    start_idx = price_series.index.get_loc(price_series.index[price_series.index >= pd.Timestamp('2025-01-01')][0])
    seed = 42
    n_positions = 30

    stop_values = [0.0, 0.001, 0.005, 0.01, 0.02]
    hold_pairs = [(1, 10), (1, 30), (1, 60)]

    rows = []
    for sb in stop_values:
        for (mi, ma) in hold_pairs:
            res = run_single_experiment(price_series, start_idx, seed, n_positions, mi, ma, sb)
            rows.append(res)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False)
    # print a short summary
    try:
        best = out_df.loc[out_df['agent_total_pnl'].idxmax()]
        print('Diagnostics complete. Results saved to', output_csv)
        print('Best agent_total_pnl configuration:')
        print(best.to_dict())
    except Exception:
        print('Diagnostics complete. Results saved to', output_csv)
    return out_df


if __name__ == '__main__':
    df = run_diagnostics()
    print(df.head())
