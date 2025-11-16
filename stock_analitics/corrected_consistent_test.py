"""
Test corregido: usa series de datos consistentes con el entrenamiento del modelo.
El modelo TF fue entrenado con series de ~731 días (2024-2025), así que los tests
deben usar series similares en longitud para que las características coincidan.
"""

import pandas as pd
import numpy as np
import optimize_params_tf
import rule_agent
from datetime import datetime
import json

def generate_consistent_price_series(seed, volatility=2.0, trend=0.0, noise_type='normal',
                                   market_regime='normal'):
    """
    Genera series de precios consistentes con el entrenamiento del modelo.
    Usa el mismo rango base (2024-2025) pero con diferentes parámetros.
    """
    # Mantener el mismo rango base que el entrenamiento
    dates = pd.date_range('2024-01-01', '2025-12-31', freq='D')
    rs = np.random.RandomState(seed)
    n_points = len(dates)

    # Base price
    base_price = 100.0

    # Trend component (similar al entrenamiento pero variable)
    if trend >= 0:
        trend_component = np.linspace(0, trend * n_points * 0.001, n_points)  # Tendencia alcista
    else:
        trend_component = np.linspace(0, trend * n_points * 0.001, n_points)  # Tendencia bajista

    # Volatility (variable)
    vol = np.full(n_points, volatility)

    # Noise generation (diferentes tipos)
    if noise_type == 'normal':
        noise = rs.randn(n_points)
    elif noise_type == 'laplace':
        noise = rs.laplace(0, 1, n_points)
    elif noise_type == 'student_t':
        noise = rs.standard_t(3, n_points)
    elif noise_type == 'uniform':
        noise = rs.uniform(-1.732, 1.732, n_points)
    else:
        noise = rs.randn(n_points)

    # Market regime effects
    if market_regime == 'crash':
        # Simular un crash en el medio de la serie
        crash_start = n_points // 2
        crash_end = min(crash_start + 30, n_points)
        crash_effect = np.zeros(n_points)
        crash_effect[crash_start:crash_end] = np.linspace(0, -20, crash_end - crash_start)
        trend_component += crash_effect
    elif market_regime == 'bubble':
        # Simular una burbuja
        bubble_center = n_points // 2
        bubble_width = 60
        x = np.arange(n_points) - bubble_center
        bubble_effect = 30 * np.exp(-0.0001 * x**2)
        trend_component += bubble_effect

    # Combine components (similar al entrenamiento original)
    scaled_noise = noise * vol
    price_changes = trend_component + scaled_noise
    prices = base_price + np.cumsum(price_changes)

    # Ensure no negative prices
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
    print(f"Price series: {len(price_series)} days (consistent with training), {n_positions} trades")

    # Get optimized params
    try:
        cfg, probs = optimize_params_tf.infer_best_params(price_series)
        print(f"Optimized params: {cfg}")
    except Exception as e:
        print(f"Error getting optimized params: {str(e)[:100]}...")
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
        print(f"Error running agent: {str(e)[:100]}...")
        agent_pnl = 0.0
        agent_trades = 0

    # Run random simulator
    try:
        random_trades = run_random_simulator(price_series, n_positions=n_positions, seed=seed)
        random_pnl = random_trades['pnl'].sum()
        print(f"Random: P&L=${random_pnl:.2f}, {len(random_trades)} trades")
    except Exception as e:
        print(f"Error running random simulator: {str(e)[:100]}...")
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
    """Run corrected tests with consistent data series."""
    print("Starting CORRECTED tests with CONSISTENT data series...")
    print("=" * 70)

    results = []

    # Test scenarios with different parameters but CONSISTENT date ranges
    scenarios = [
        ("Base_Training_Data", 42, 2.0, 0.0, 'normal', 'normal'),  # Exactamente como el entrenamiento
        ("High_Volatility", 100, 4.0, 0.0, 'normal', 'normal'),
        ("Low_Volatility", 101, 1.0, 0.0, 'normal', 'normal'),
        ("Bull_Trend", 102, 2.0, 50.0, 'normal', 'normal'),  # Tendencia alcista fuerte
        ("Bear_Trend", 103, 2.0, -30.0, 'normal', 'normal'),  # Tendencia bajista
        ("Heavy_Tails", 104, 2.0, 0.0, 'laplace', 'normal'),
        ("Market_Crash", 105, 2.0, 0.0, 'normal', 'crash'),
        ("Bubble_Market", 106, 2.0, 0.0, 'normal', 'bubble'),
        ("Student_T_Noise", 107, 2.0, 0.0, 'student_t', 'normal'),
        ("Uniform_Noise", 108, 2.0, 0.0, 'uniform', 'normal'),
    ]

    # Test different trade counts
    trade_counts = [5, 10, 20, 30, 50, 75, 100]

    print(f"Testing {len(scenarios)} parameter combinations × {len(trade_counts)} trade counts = {len(scenarios) * len(trade_counts)} total scenarios...")

    for scenario_name, seed, vol, trend, noise, regime in scenarios:
        for n_trades in trade_counts:
            full_scenario = f"{scenario_name}_{n_trades}trades"

            try:
                # Generate price series with consistent date range
                price_series = generate_consistent_price_series(
                    seed=seed,
                    volatility=vol,
                    trend=trend,
                    noise_type=noise,
                    market_regime=regime
                )

                # Run test
                result = test_scenario(full_scenario, price_series, n_positions=n_trades, seed=seed)
                results.append(result)

                print(f"✓ Completed {full_scenario}")

            except Exception as e:
                print(f"✗ Error in {full_scenario}: {str(e)[:100]}...")
                continue

    # Summary
    print("\n" + "=" * 70)
    print("CORRECTED RESULTS SUMMARY (CONSISTENT DATA)")
    print("=" * 70)

    if results:
        agent_wins = sum(1 for r in results if r['agent_pnl'] > r['random_pnl'])
        total_agent_pnl = sum(r['agent_pnl'] for r in results)
        total_random_pnl = sum(r['random_pnl'] for r in results)

        print(f"Escenarios probados: {len(results)}")
        print(f"Escenarios ganados por agente: {agent_wins}")
        print(".1f")
        print(".2f")
        print(".2f")
        print(".2f")

        # Performance by trade count
        by_trade_count = {}
        for r in results:
            n = r['n_positions_requested']
            if n not in by_trade_count:
                by_trade_count[n] = []
            by_trade_count[n].append(r)

        print("\n=== RENDIMIENTO POR NÚMERO DE TRADES ===")
        for n_trades in sorted(by_trade_count.keys()):
            scenarios = by_trade_count[n_trades]
            wins = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl'])
            win_rate = wins / len(scenarios) * 100
            agent_avg = sum(r['agent_pnl'] for r in scenarios) / len(scenarios)
            random_avg = sum(r['random_pnl'] for r in scenarios) / len(scenarios)
            advantage = agent_avg - random_avg

            print("3d")

    # Save results
    with open('corrected_consistent_test_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResultados guardados en corrected_consistent_test_results.json")
    print(f"Total escenarios: {len(results)}")

if __name__ == '__main__':
    main()