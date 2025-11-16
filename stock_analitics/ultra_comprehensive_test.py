"""
Ultra-comprehensive testing of the optimized rule agent vs random simulator.
Tests with different sample sizes, date ranges, volatilities, trends, seeds, AND trade counts.
"""

import pandas as pd
import numpy as np
import optimize_params_tf
import rule_agent
from datetime import datetime
import json
import itertools

def generate_price_series(start_date, end_date, seed, volatility=2.0, trend=0.0, noise_type='normal'):
    """Generate synthetic price series with different characteristics and noise types."""
    dates = pd.date_range(start_date, end_date, freq='D')
    rs = np.random.RandomState(seed)

    # Add trend component
    trend_component = np.linspace(0, trend * len(dates), len(dates))

    # Different noise types
    if noise_type == 'normal':
        noise = rs.randn(len(dates)) * volatility
    elif noise_type == 'laplace':
        noise = rs.laplace(0, volatility/2, len(dates))  # Laplace has heavier tails
    elif noise_type == 'uniform':
        noise = rs.uniform(-volatility*1.732, volatility*1.732, len(dates))  # Same variance as normal
    elif noise_type == 'student_t':
        noise = rs.standard_t(3, len(dates)) * volatility  # t-distribution with df=3 (heavy tails)
    else:
        noise = rs.randn(len(dates)) * volatility

    prices = 100 + trend_component + np.cumsum(noise)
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
    print(f"Price series: {len(price_series)} days, {n_positions} trades, from {price_series.index[0].date()} to {price_series.index[-1].date()}")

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
        'n_positions_requested': n_positions,
        'params': cfg,
        'series_length': len(price_series),
        'start_date': str(price_series.index[0].date()),
        'end_date': str(price_series.index[-1].date())
    }

def main():
    """Run ultra-comprehensive tests."""
    print("Starting ULTRA-comprehensive testing of optimized rule agent...")
    print("=" * 70)

    results = []

    # Define test parameters
    trade_counts = [5, 10, 15, 20, 30, 50, 75, 100]  # Different numbers of trades
    noise_types = ['normal', 'laplace', 'uniform', 'student_t']  # Different noise distributions

    # Base scenarios with different characteristics
    base_scenarios = [
        # Different lengths
        ("Short_100d", '2024-01-01', '2024-04-09', 1, 2.0, 0.0, 'normal'),
        ("Medium_200d", '2024-01-01', '2024-07-19', 2, 2.0, 0.0, 'normal'),
        ("Long_500d", '2024-01-01', '2025-05-15', 3, 2.0, 0.0, 'normal'),

        # Different date ranges
        ("Early_2024", '2024-01-01', '2024-06-30', 4, 2.0, 0.0, 'normal'),
        ("Mid_2024", '2024-04-01', '2024-09-27', 5, 2.0, 0.0, 'normal'),
        ("Late_2024", '2024-07-01', '2024-12-27', 6, 2.0, 0.0, 'normal'),

        # Different volatilities
        ("Low_Vol", '2024-01-01', '2024-12-31', 7, 1.0, 0.0, 'normal'),
        ("High_Vol", '2024-01-01', '2024-12-31', 8, 4.0, 0.0, 'normal'),

        # Different trends
        ("Bull_Trend", '2024-01-01', '2024-12-31', 9, 2.0, 0.5, 'normal'),
        ("Bear_Trend", '2024-01-01', '2024-12-31', 10, 2.0, -0.5, 'normal'),

        # Different noise types
        ("Heavy_Tails", '2024-01-01', '2024-12-31', 11, 2.0, 0.0, 'laplace'),
        ("Uniform_Noise", '2024-01-01', '2024-12-31', 12, 2.0, 0.0, 'uniform'),
        ("Student_T", '2024-01-01', '2024-12-31', 13, 2.0, 0.0, 'student_t'),
    ]

    # Generate all combinations
    total_tests = len(base_scenarios) * len(trade_counts)
    print(f"Running {total_tests} test combinations...")

    test_count = 0
    for scenario_name, start_date, end_date, seed, vol, trend, noise in base_scenarios:
        for n_trades in trade_counts:
            test_count += 1
            full_scenario = f"{scenario_name}_{n_trades}trades"

            # Generate price series
            price_series = generate_price_series(start_date, end_date, seed, vol, trend, noise)

            # Run test
            result = test_scenario(full_scenario, price_series, n_positions=n_trades, seed=seed)
            results.append(result)

            # Progress indicator
            if test_count % 10 == 0:
                print(f"Completed {test_count}/{total_tests} tests...")

    # Summary
    print("\n" + "=" * 70)
    print("ULTRA-COMPREHENSIVE RESULTS SUMMARY")
    print("=" * 70)

    agent_wins = 0
    total_agent_pnl = 0
    total_random_pnl = 0
    wins_by_trade_count = {}
    pnl_by_trade_count = {}

    for r in results:
        agent_pnl = r['agent_pnl']
        random_pnl = r['random_pnl']
        n_trades = r['n_positions_requested']

        total_agent_pnl += agent_pnl
        total_random_pnl += random_pnl

        if agent_pnl > random_pnl:
            agent_wins += 1
            wins_by_trade_count[n_trades] = wins_by_trade_count.get(n_trades, 0) + 1

        pnl_by_trade_count[n_trades] = pnl_by_trade_count.get(n_trades, {'agent': 0, 'random': 0})
        pnl_by_trade_count[n_trades]['agent'] += agent_pnl
        pnl_by_trade_count[n_trades]['random'] += random_pnl

    print(f"\nOverall: Agent won {agent_wins}/{len(results)} scenarios ({agent_wins/len(results)*100:.1f}%)")
    print(".2f")
    print(".2f")
    print(".2f")

    print("\n=== PERFORMANCE BY TRADE COUNT ===")
    for n_trades in sorted(pnl_by_trade_count.keys()):
        agent_total = pnl_by_trade_count[n_trades]['agent']
        random_total = pnl_by_trade_count[n_trades]['random']
        wins = wins_by_trade_count.get(n_trades, 0)
        total_scenarios = len([r for r in results if r['n_positions_requested'] == n_trades])
        win_rate = wins / total_scenarios * 100 if total_scenarios > 0 else 0

        print("5d")

    # Save detailed results
    with open('ultra_comprehensive_test_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print("\nDetailed results saved to ultra_comprehensive_test_results.json")

if __name__ == '__main__':
    main()