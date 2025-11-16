import json

print('=== MEJORES PARAMETROS POR ESCENARIO ===')

with open('mega_comprehensive_test_results.json', 'r') as f:
    results = json.load(f)

param_performance = {}
for r in results:
    if r['agent_pnl'] > r['random_pnl']:
        params = str(r['params'])
        if params not in param_performance:
            param_performance[params] = {'wins': 0, 'total_pnl': 0, 'count': 0}
        param_performance[params]['wins'] += 1
        param_performance[params]['total_pnl'] += r['agent_pnl']
        param_performance[params]['count'] += 1

print('Configuraciones mas exitosas:')
for params, stats in sorted(param_performance.items(), key=lambda x: x[1]['wins'], reverse=True)[:5]:
    win_rate = stats['wins'] / stats['count'] * 100
    avg_pnl = stats['total_pnl'] / stats['count']
    print(f"  {params}: {stats['wins']}/{stats['count']} victorias ({win_rate:.1f}%), P&L avg: ${avg_pnl:.2f}")