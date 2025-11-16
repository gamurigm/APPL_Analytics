"""
Comprehensive testing of the optimized rule agent vs random simulator.
Tests with different sample sizes, date ranges, and seeds.
"""

import pandas as pd
import numpy as np
import optimize_params_tf
import rule_agent
from datetime import datetime
import json

def generate_price_series(start_date, end_date, seed, volatility=2.0, trend=0.0):
    """Generate synthetic price series with different characteristics."""
    dates = pd.date_range(start_date, end_date, freq='D')
    rs = np.random.RandomState(seed)
    # Add trend component
    trend_component = np.linspace(0, trend * len(dates), len(dates))
    # Random walk with volatility
    random_walk = np.cumsum(rs.randn(len(dates)) * volatility)
    prices = 100 + trend_component + random_walk
    return pd.Series(prices, index=dates, name='close')

def run_random_simulator(price_series, n_positions=30, min_hold=1, max_hold=30, seed=None):
    """Run random simulator for comparison."""
    rs = np.random.RandomState(seed)
    dates = price_series.index
    trades = []

    for i in range(n_positions):
        entry_idx = rs.randint(0, len(dates) - max_hold)
        hold_days = rs.randint(min_hold, max_hold + 1)
        exit_idx = min(entry_idx + hold_days, len(dates) - 1)

        entry_price = float(price_series.iloc[entry_idx])
        exit_price = float(price_series.iloc[exit_idx])
        direction = rs.choice([1, -1])
        pnl = direction * (exit_price - entry_price)

        trades.append({
            'pnl': pnl,
            'direction': 'LONG' if direction == 1 else 'SHORT'
        })

    return pd.DataFrame(trades)

def test_scenario(scenario_name, price_series, n_positions=30, seed=42):
    """Test one scenario: agent vs random simulator."""
    print(f"\n=== Testing {scenario_name} ===")
    print(f"Price series: {len(price_series)} days, from {price_series.index[0].date()} to {price_series.index[-1].date()}")

    # Get optimized params
    try:
        cfg, probs = optimize_params_tf.infer_best_params(price_series)
        print(f"Optimized params: {cfg}")
    except Exception as e:
        print(f"Error getting optimized params: {e}")
        cfg = {'stop_buffer_pct': 0.005, 'min_hold': 1, 'max_hold': 10}

    # Run agent
    try:
        _, _, agent_metrics = rule_agent.run_agent(
            price_series,
            start_idx=0,
            end_idx=None,
            seed=seed,
            n_positions=n_positions,
            min_hold=cfg['min_hold'],
            max_hold=cfg['max_hold'],
            stop_buffer_pct=cfg['stop_buffer_pct']
        )
        agent_pnl = agent_metrics['total_pnl']
        agent_trades = agent_metrics['num_trades']
        print(f"Agent: P&L=${agent_pnl:.2f}, {agent_trades} trades")
    except Exception as e:
        print(f"Error running agent: {e}")
        agent_pnl = 0.0
        agent_trades = 0

    # Run random simulator
    try:
        random_trades = run_random_simulator(price_series, n_positions=n_positions, seed=seed)
        random_pnl = random_trades['pnl'].sum()
        print(f"Random: P&L=${random_pnl:.2f}, {len(random_trades)} trades")
    except Exception as e:
        print(f"Error running random simulator: {e}")
        random_pnl = 0.0

    return {
        'scenario': scenario_name,
        'agent_pnl': agent_pnl,
        'random_pnl': random_pnl,
        'agent_trades': agent_trades,
        'random_trades': len(random_trades) if 'random_trades' in locals() else 0,
        'params': cfg,
        'series_length': len(price_series),
        'start_date': str(price_series.index[0].date()),
        'end_date': str(price_series.index[-1].date())
    }

def main():
    """Run comprehensive tests."""
    print("Starting comprehensive testing of optimized rule agent...")
    print("=" * 60)

    results = []

    # Test scenarios
    scenarios = [
        # Different lengths
        ("Short Series (100 days)", generate_price_series('2024-01-01', '2024-04-09', seed=1)),
        ("Medium Series (200 days)", generate_price_series('2024-01-01', '2024-07-19', seed=2)),
        ("Long Series (500 days)", generate_price_series('2024-01-01', '2025-05-15', seed=3)),

        # Different date ranges
        ("Early 2024", generate_price_series('2024-01-01', '2024-06-30', seed=4)),
        ("Mid 2024", generate_price_series('2024-04-01', '2024-09-27', seed=5)),
        ("Late 2024", generate_price_series('2024-07-01', '2024-12-27', seed=6)),

        # Different volatilities
        ("Low Volatility", generate_price_series('2024-01-01', '2024-12-31', seed=7, volatility=1.0)),
        ("High Volatility", generate_price_series('2024-01-01', '2024-12-31', seed=8, volatility=4.0)),

        # Different trends
        ("Bull Trend", generate_price_series('2024-01-01', '2024-12-31', seed=9, trend=0.5)),
        ("Bear Trend", generate_price_series('2024-01-01', '2024-12-31', seed=10, trend=-0.5)),

        # Different seeds (same parameters, different randomness)
        ("Seed 100", generate_price_series('2024-01-01', '2024-12-31', seed=100)),
        ("Seed 200", generate_price_series('2024-01-01', '2024-12-31', seed=200)),
        ("Seed 300", generate_price_series('2024-01-01', '2024-12-31', seed=300)),
    ]

    for scenario_name, price_series in scenarios:
        result = test_scenario(scenario_name, price_series)
        results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY OF RESULTS")
    print("=" * 60)

    agent_wins = 0
    total_agent_pnl = 0
    total_random_pnl = 0

    for r in results:
        agent_pnl = r['agent_pnl']
        random_pnl = r['random_pnl']
        total_agent_pnl += agent_pnl
        total_random_pnl += random_pnl

        if agent_pnl > random_pnl:
            agent_wins += 1
            status = "WIN"
        elif agent_pnl < random_pnl:
            status = "LOSE"
        else:
            status = "TIE"

        scenario_name = r['scenario']
        print(f"{scenario_name:<25} | Agent: ${agent_pnl:>8.2f} | Random: ${random_pnl:>8.2f} | {status}")

    print(f"\nOverall: Agent won {agent_wins}/{len(results)} scenarios ({agent_wins/len(results)*100:.1f}%)")
    print(f"Total Agent P&L: ${total_agent_pnl:.2f}")
    print(f"Total Random P&L: ${total_random_pnl:.2f}")
    print(f"Agent Advantage: ${total_agent_pnl - total_random_pnl:.2f}")

    # Save detailed results
    with open('comprehensive_test_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print("\nDetailed results saved to comprehensive_test_results.json")

if __name__ == '__main__':
    main()