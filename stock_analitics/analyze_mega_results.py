"""
Analyze the MEGA-comprehensive test results with extreme variability.
"""

import json
import pandas as pd
from collections import defaultdict
import numpy as np

def analyze_mega_results():
    # Load results
    with open('mega_comprehensive_test_results.json', 'r') as f:
        results = json.load(f)

    print("🚀 ANÁLISIS DE RESULTADOS MEGA-COMPREHENSIVOS 🚀")
    print("=" * 70)

    print(f"Total escenarios probados: {len(results)}")
    if results:
        agent_wins = sum(1 for r in results if r['agent_pnl'] > r['random_pnl'])
        total_agent_pnl = sum(r['agent_pnl'] for r in results)
        total_random_pnl = sum(r['random_pnl'] for r in results)

        print(f"Escenarios ganados por agente: {agent_wins}")
        print(".1f")
        print(".2f")
        print(".2f")
        print(".2f")

    # Performance by trade count
    print("\n" + "=" * 60)
    print("RENDIMIENTO POR NÚMERO DE TRADES")
    print("=" * 60)

    by_trade_count = defaultdict(list)
    for r in results:
        by_trade_count[r['n_positions_requested']].append(r)

    trade_counts = sorted(by_trade_count.keys())
    for n_trades in trade_counts:
        scenarios = by_trade_count[n_trades]
        wins = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl'])
        total_scenarios = len(scenarios)
        win_rate = wins / total_scenarios * 100

        agent_pnl_total = sum(r['agent_pnl'] for r in scenarios)
        random_pnl_total = sum(r['random_pnl'] for r in scenarios)
        advantage = agent_pnl_total - random_pnl_total

        agent_avg = agent_pnl_total / total_scenarios
        random_avg = random_pnl_total / total_scenarios

        print("3d")
        print("5.1f")
        print("8.2f")
        print("8.2f")
        print("8.2f")
        print()

    # Find optimal trade counts
    trade_performance = {}
    for n_trades in trade_counts:
        scenarios = by_trade_count[n_trades]
        agent_pnl_total = sum(r['agent_pnl'] for r in scenarios)
        random_pnl_total = sum(r['random_pnl'] for r in scenarios)
        advantage = agent_pnl_total - random_pnl_total
        win_rate = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl']) / len(scenarios) * 100
        trade_performance[n_trades] = {
            'advantage': advantage,
            'win_rate': win_rate,
            'avg_advantage': advantage / len(scenarios)
        }

    best_advantage = max(trade_performance.items(), key=lambda x: x[1]['advantage'])
    best_win_rate = max(trade_performance.items(), key=lambda x: x[1]['win_rate'])
    best_avg_advantage = max(trade_performance.items(), key=lambda x: x[1]['avg_advantage'])

    print("🏆 OPTIMOS NÚMEROS DE TRADES:")
    print(f"  Mayor ventaja total: {best_advantage[0]} trades (${best_advantage[1]['advantage']:.2f})")
    print(f"  Mayor tasa de éxito: {best_win_rate[0]} trades ({best_win_rate[1]['win_rate']:.1f}%)")
    print(f"  Mayor ventaja promedio: {best_avg_advantage[0]} trades (${best_avg_advantage[1]['avg_advantage']:.2f})")

    # Analyze by scenario characteristics (extract from scenario names)
    print("\n" + "=" * 60)
    print("ANÁLISIS POR CARACTERÍSTICAS DEL ESCENARIO")
    print("=" * 60)

    # Extract characteristics from scenario names
    characteristics = defaultdict(lambda: defaultdict(list))

    for r in results:
        scenario = r['scenario']
        parts = scenario.split('_')

        if len(parts) >= 8:
            try:
                freq = parts[3]
                timeframe = parts[4]
                volatility = parts[5]
                trend = parts[6]
                noise = parts[7]
                regime = parts[8] if len(parts) > 8 else 'normal'

                # Group by each characteristic
                for char_type, char_value in [('freq', freq), ('vol', volatility),
                                            ('trend', trend), ('noise', noise), ('regime', regime)]:
                    characteristics[char_type][char_value].append(r)
            except:
                continue

    # Analyze each characteristic
    for char_type, char_groups in characteristics.items():
        print(f"\n{char_type.upper()} ANALYSIS:")
        for char_value, scenarios in char_groups.items():
            if len(scenarios) >= 5:  # Only show if we have enough samples
                wins = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl'])
                win_rate = wins / len(scenarios) * 100
                avg_advantage = sum(r['agent_pnl'] - r['random_pnl'] for r in scenarios) / len(scenarios)
                print("12")

    # Statistical summary
    print("\n" + "=" * 60)
    print("RESUMEN ESTADÍSTICO")
    print("=" * 60)

    agent_pnls = [r['agent_pnl'] for r in results]
    random_pnls = [r['random_pnl'] for r in results]
    advantages = [r['agent_pnl'] - r['random_pnl'] for r in results]

    print("AGENTE:")
    print(f"  Media P&L: ${np.mean(agent_pnls):.2f}")
    print(f"  Mediana P&L: ${np.median(agent_pnls):.2f}")
    print(f"  Desviación estándar: ${np.std(agent_pnls):.2f}")
    print(f"  P&L máximo: ${np.max(agent_pnls):.2f}")
    print(f"  P&L mínimo: ${np.min(agent_pnls):.2f}")

    print("\nALEATORIO:")
    print(f"  Media P&L: ${np.mean(random_pnls):.2f}")
    print(f"  Mediana P&L: ${np.median(random_pnls):.2f}")
    print(f"  Desviación estándar: ${np.std(random_pnls):.2f}")

    print("\nVENTAJA DEL AGENTE:")
    print(f"  Media ventaja: ${np.mean(advantages):.2f}")
    print(f"  Mediana ventaja: ${np.median(advantages):.2f}")
    print(f"  Desviación estándar: ${np.std(advantages):.2f}")
    print(f"  Mayor ventaja: ${np.max(advantages):.2f}")
    print(f"  Menor ventaja: ${np.min(advantages):.2f}")

    # Win rate confidence interval
    win_rate = agent_wins / len(results)
    se = np.sqrt(win_rate * (1 - win_rate) / len(results))
    ci_lower = max(0, win_rate - 1.96 * se)
    ci_upper = min(1, win_rate + 1.96 * se)

    print(f"\nIntervalo de confianza 95% para tasa de éxito: {ci_lower:.1%} - {ci_upper:.1%}")

if __name__ == '__main__':
    analyze_mega_results()