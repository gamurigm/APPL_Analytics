"""
Analyze the ultra-comprehensive test results.
"""

import json
import pandas as pd
from collections import defaultdict

def analyze_results():
    # Load results
    with open('ultra_comprehensive_test_results.json', 'r') as f:
        results = json.load(f)

    print("ANÁLISIS DE RESULTADOS ULTRA-COMPREHENSIVOS")
    print("=" * 60)

    # Group by trade count
    by_trade_count = defaultdict(list)
    for r in results:
        by_trade_count[r['n_positions_requested']].append(r)

    print(f"Total escenarios probados: {len(results)}")
    print(f"Escenarios ganados por agente: {sum(1 for r in results if r['agent_pnl'] > r['random_pnl'])}")
    print(".1f")

    print("\n" + "=" * 50)
    print("RENDIMIENTO POR NÚMERO DE TRADES")
    print("=" * 50)

    trade_counts = sorted(by_trade_count.keys())
    for n_trades in trade_counts:
        scenarios = by_trade_count[n_trades]
        wins = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl'])
        total_scenarios = len(scenarios)
        win_rate = wins / total_scenarios * 100

        agent_pnl_total = sum(r['agent_pnl'] for r in scenarios)
        random_pnl_total = sum(r['random_pnl'] for r in scenarios)
        advantage = agent_pnl_total - random_pnl_total

        print("2d")
        print("6.1f")
        print("8.2f")
        print("8.2f")
        print("8.2f")
        print()

    # Best and worst performing trade counts
    trade_performance = {}
    for n_trades in trade_counts:
        scenarios = by_trade_count[n_trades]
        agent_pnl_total = sum(r['agent_pnl'] for r in scenarios)
        random_pnl_total = sum(r['random_pnl'] for r in scenarios)
        advantage = agent_pnl_total - random_pnl_total
        win_rate = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl']) / len(scenarios) * 100
        trade_performance[n_trades] = {'advantage': advantage, 'win_rate': win_rate}

    best_advantage = max(trade_performance.items(), key=lambda x: x[1]['advantage'])
    best_win_rate = max(trade_performance.items(), key=lambda x: x[1]['win_rate'])

    print("🏆 MEJORES RENDIMIENTOS:")
    print(f"  Mayor ventaja absoluta: {best_advantage[0]} trades (${best_advantage[1]['advantage']:.2f})")
    print(f"  Mayor tasa de éxito: {best_win_rate[0]} trades ({best_win_rate[1]['win_rate']:.1f}%)")

    # Analysis by scenario type
    print("\n" + "=" * 50)
    print("ANÁLISIS POR TIPO DE ESCENARIO")
    print("=" * 50)

    scenario_types = defaultdict(list)
    for r in results:
        scenario_base = r['scenario'].split('_')[0]  # Get base scenario name
        scenario_types[scenario_base].append(r)

    for scenario_type, scenarios in scenario_types.items():
        wins = sum(1 for r in scenarios if r['agent_pnl'] > r['random_pnl'])
        total = len(scenarios)
        win_rate = wins / total * 100
        agent_avg = sum(r['agent_pnl'] for r in scenarios) / total
        random_avg = sum(r['random_pnl'] for r in scenarios) / total

        print("15")

if __name__ == '__main__':
    analyze_results()