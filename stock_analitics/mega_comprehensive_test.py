"""
MEGA-comprehensive testing of the optimized rule agent vs random simulator.
Extreme variability: different timeframes, volatilities, trends, noise distributions,
trading frequencies, market conditions, and agent parameter combinations.
"""

import pandas as pd
import numpy as np
import optimize_params_tf
import rule_agent
from datetime import datetime, timedelta
import json
import random
from scipy import stats

def generate_extreme_price_series(start_date, end_date, seed, volatility_profile='constant',
                                 trend_profile='linear', noise_dist='normal', frequency='daily',
                                 market_regime='normal', extreme_events=True):
    """Generate synthetic price series with extreme variability."""

    # Handle different frequencies
    if frequency == 'daily':
        dates = pd.date_range(start_date, end_date, freq='D')
    elif frequency == 'weekdays':
        dates = pd.date_range(start_date, end_date, freq='B')  # Business days
    elif frequency == 'weekly':
        dates = pd.date_range(start_date, end_date, freq='W')
    elif frequency == 'biweekly':
        dates = pd.date_range(start_date, end_date, freq='2W')
    else:
        dates = pd.date_range(start_date, end_date, freq='D')

    rs = np.random.RandomState(seed)
    n_points = len(dates)

    # Base price
    base_price = 100.0

    # Generate trend component
    if trend_profile == 'linear':
        trend = np.linspace(0, 0.5 * n_points, n_points)  # 0.5% per period trend
    elif trend_profile == 'exponential':
        trend = np.exp(np.linspace(0, 0.001 * n_points, n_points)) - 1
        trend = trend * 50  # Scale to reasonable levels
    elif trend_profile == 'cyclic':
        t = np.linspace(0, 4*np.pi, n_points)
        trend = 20 * np.sin(t) + 10 * np.sin(2*t)  # Multiple cycles
    elif trend_profile == 'random_walk_trend':
        trend = np.cumsum(rs.randn(n_points) * 0.1)  # Slow random walk
    elif trend_profile == 'none':
        trend = np.zeros(n_points)
    else:
        trend = np.linspace(0, 0.3 * n_points, n_points)

    # Generate volatility profile
    if volatility_profile == 'constant':
        vol = np.full(n_points, 2.0)
    elif volatility_profile == 'increasing':
        vol = np.linspace(1.0, 4.0, n_points)
    elif volatility_profile == 'decreasing':
        vol = np.linspace(4.0, 1.0, n_points)
    elif volatility_profile == 'spike':
        vol = np.full(n_points, 2.0)
        spike_idx = rs.randint(n_points//4, 3*n_points//4)
        vol[spike_idx:spike_idx+10] = 8.0  # Volatility spike
    elif volatility_profile == 'cluster':
        vol = np.full(n_points, 1.0)
        # Create volatility clusters
        for i in range(0, n_points, 50):
            if rs.random() < 0.3:  # 30% chance of cluster
                cluster_size = rs.randint(5, 20)
                end_idx = min(i + cluster_size, n_points)
                vol[i:end_idx] = rs.uniform(3.0, 6.0)
    elif volatility_profile == 'garch_like':
        vol = np.full(n_points, 2.0)
        for i in range(1, n_points):
            vol[i] = 0.1 + 0.8 * vol[i-1] + 0.1 * abs(rs.randn())
    else:
        vol = np.full(n_points, 2.0)

    # Generate noise based on distribution
    if noise_dist == 'normal':
        noise = rs.randn(n_points)
    elif noise_dist == 'laplace':
        noise = rs.laplace(0, 1, n_points)
    elif noise_dist == 'student_t':
        noise = rs.standard_t(3, n_points)  # df=3 for heavy tails
    elif noise_dist == 'uniform':
        noise = rs.uniform(-1.732, 1.732, n_points)  # Same variance as normal
    elif noise_dist == 'beta':
        # Beta distribution scaled to have mean 0 and reasonable variance
        beta_noise = rs.beta(2, 2, n_points) - 0.5
        noise = beta_noise * 2.5
    elif noise_dist == 'gamma':
        gamma_noise = rs.gamma(2, 1, n_points) - 2
        noise = gamma_noise * 0.8
    elif noise_dist == 'skewed':
        # Mixture of normal and exponential for skewness
        noise = np.where(rs.random(n_points) < 0.7,
                        rs.randn(n_points),
                        rs.exponential(1, n_points) - 1)
    else:
        noise = rs.randn(n_points)

    # Apply market regime effects
    if market_regime == 'crash':
        # Simulate a market crash
        crash_start = n_points // 2
        crash_size = min(50, n_points - crash_start)
        crash_effect = np.linspace(0, -30, crash_size)  # 30 point drop
        trend[crash_start:crash_start+crash_size] += crash_effect
    elif market_regime == 'bubble':
        # Simulate a bubble
        bubble_center = n_points // 2
        bubble_size = min(100, n_points)
        x = np.linspace(-2, 2, bubble_size)
        bubble_effect = 40 * np.exp(-x**2)  # Gaussian bubble
        start_idx = max(0, bubble_center - bubble_size//2)
        end_idx = min(n_points, bubble_center + bubble_size//2)
        trend[start_idx:end_idx] += bubble_effect[:end_idx-start_idx]
    elif market_regime == 'sideways':
        # Very little trend
        trend = trend * 0.1

    # Add extreme events if requested
    if extreme_events and rs.random() < 0.3:  # 30% chance of extreme event
        event_type = rs.choice(['flash_crash', 'gap_up', 'gap_down', 'high_vol_day'])
        event_idx = rs.randint(n_points//3, 2*n_points//3)

        if event_type == 'flash_crash':
            # Sudden drop and recovery
            trend[event_idx] -= 15
            if event_idx + 1 < n_points:
                trend[event_idx + 1] += 10
        elif event_type == 'gap_up':
            trend[event_idx] += 8
        elif event_type == 'gap_down':
            trend[event_idx] -= 8
        elif event_type == 'high_vol_day':
            vol[event_idx] *= 3

    # Combine components
    scaled_noise = noise * vol
    price_changes = trend + scaled_noise
    prices = base_price + np.cumsum(price_changes)

    # Ensure no negative prices (though unlikely)
    prices = np.maximum(prices, 0.1)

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
    print(f"Price series: {len(price_series)} points, {n_positions} trades")

    # Get optimized params
    try:
        cfg, probs = optimize_params_tf.infer_best_params(price_series)
        print(f"Optimized params: {cfg}")
    except Exception as e:
        print(f"Error getting optimized params: {str(e)[:50]}...")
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
        print(f"Error running agent: {str(e)[:50]}...")
        agent_pnl = 0.0
        agent_trades = 0

    # Run random simulator
    try:
        random_trades = run_random_simulator(price_series, n_positions=n_positions, seed=seed)
        random_pnl = random_trades['pnl'].sum()
        print(f"Random: P&L=${random_pnl:.2f}, {len(random_trades)} trades")
    except Exception as e:
        print(f"Error running random simulator: {str(e)[:50]}...")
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
        'start_date': str(price_series.index[0].date()) if len(price_series) > 0 else 'N/A',
        'end_date': str(price_series.index[-1].date()) if len(price_series) > 0 else 'N/A'
    }

def main():
    """Run MEGA-comprehensive tests with extreme variability."""
    print("Starting MEGA-comprehensive testing with EXTREME variability...")
    print("=" * 80)

    results = []

    # Define extreme test parameters
    trade_counts = [3, 5, 8, 12, 20, 30, 50, 75, 100, 150]  # More trade count options
    frequencies = ['daily', 'weekdays', 'weekly', 'biweekly']
    timeframes = [
        ('1month', '2024-01-01', '2024-02-01'),
        ('3months', '2024-01-01', '2024-04-01'),
        ('6months', '2024-01-01', '2024-07-01'),
        ('1year', '2024-01-01', '2025-01-01'),
        ('2years', '2024-01-01', '2026-01-01'),
        ('Q1_2024', '2024-01-01', '2024-03-31'),
        ('Q2_2024', '2024-04-01', '2024-06-30'),
        ('Q3_2024', '2024-07-01', '2024-09-30'),
        ('Q4_2024', '2024-10-01', '2024-12-31'),
    ]

    volatility_profiles = ['constant', 'increasing', 'decreasing', 'spike', 'cluster', 'garch_like']
    trend_profiles = ['none', 'linear', 'exponential', 'cyclic', 'random_walk_trend']
    noise_distributions = ['normal', 'laplace', 'student_t', 'uniform', 'beta', 'gamma', 'skewed']
    market_regimes = ['normal', 'crash', 'bubble', 'sideways']

    # Sample combinations (not all, would be too many)
    # We'll create ~500 test scenarios by sampling combinations
    n_samples = 500
    random.seed(42)

    print(f"Generating {n_samples} random test combinations...")

    test_configs = []
    for i in range(n_samples):
        config = {
            'trade_count': random.choice(trade_counts),
            'frequency': random.choice(frequencies),
            'timeframe': random.choice(timeframes),
            'volatility': random.choice(volatility_profiles),
            'trend': random.choice(trend_profiles),
            'noise': random.choice(noise_distributions),
            'regime': random.choice(market_regimes),
            'extreme_events': random.choice([True, False]),
            'seed': i + 1000  # Unique seed for each test
        }
        test_configs.append(config)

    print(f"Running {len(test_configs)} MEGA test scenarios...")

    for i, config in enumerate(test_configs):
        scenario_name = f"MEGA_{i:03d}_{config['trade_count']}trades_{config['frequency']}_{config['timeframe'][0]}_{config['volatility']}_{config['trend']}_{config['noise']}_{config['regime']}"

        try:
            # Generate price series
            start_date, end_date = config['timeframe'][1], config['timeframe'][2]
            price_series = generate_extreme_price_series(
                start_date=start_date,
                end_date=end_date,
                seed=config['seed'],
                volatility_profile=config['volatility'],
                trend_profile=config['trend'],
                noise_dist=config['noise'],
                frequency=config['frequency'],
                market_regime=config['regime'],
                extreme_events=config['extreme_events']
            )

            # Run test
            result = test_scenario(scenario_name, price_series,
                                 n_positions=config['trade_count'],
                                 seed=config['seed'])
            results.append(result)

            # Progress indicator
            if (i + 1) % 50 == 0:
                print(f"Completed {i + 1}/{len(test_configs)} tests...")

        except Exception as e:
            print(f"Error in scenario {scenario_name}: {str(e)[:50]}...")
            continue

    # Summary
    print("\n" + "=" * 80)
    print("MEGA-COMPREHENSIVE RESULTS SUMMARY")
    print("=" * 80)

    if results:
        agent_wins = sum(1 for r in results if r['agent_pnl'] > r['random_pnl'])
        total_agent_pnl = sum(r['agent_pnl'] for r in results)
        total_random_pnl = sum(r['random_pnl'] for r in results)

        print(f"\nOverall: Agent won {agent_wins}/{len(results)} scenarios ({agent_wins/len(results)*100:.1f}%)")
        print(".2f")
        print(".2f")
        print(".2f")

        # Performance by trade count
        from collections import defaultdict
        by_trade_count = defaultdict(list)
        for r in results:
            by_trade_count[r['n_positions_requested']].append(r)

        print("\n=== PERFORMANCE BY TRADE COUNT ===")
        for n_trades in sorted(by_trade_count.keys()):
            scenarios = by_trade_count[n_trades]
            wins = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl'])
            win_rate = wins / len(scenarios) * 100 if scenarios else 0
            agent_avg = sum(r['agent_pnl'] for r in scenarios) / len(scenarios) if scenarios else 0
            random_avg = sum(r['random_pnl'] for r in scenarios) / len(scenarios) if scenarios else 0

            print("5d")

    # Save detailed results
    with open('mega_comprehensive_test_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nDetailed results saved to mega_comprehensive_test_results.json")
    print(f"Total scenarios tested: {len(results)}")

if __name__ == '__main__':
    main()