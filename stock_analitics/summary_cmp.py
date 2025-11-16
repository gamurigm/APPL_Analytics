import pandas as pd
import json

fp = r"c:\Users\gamur\OneDrive - UNIVERSIDAD DE LAS FUERZAS ARMADAS ESPE\practica\stock_analitics\comparison_real.csv"

df = pd.read_csv(fp)
res = {
    'count': len(df),
    'mean_agent': float(df['agent_total_pnl'].mean()),
    'std_agent': float(df['agent_total_pnl'].std()),
    'median_agent': float(df['agent_total_pnl'].median()),
    'mean_baseline': float(df['baseline_total_pnl'].mean()),
    'std_baseline': float(df['baseline_total_pnl'].std()),
    'median_baseline': float(df['baseline_total_pnl'].median()),
    'agent_beats_baseline_fraction': float((df['agent_total_pnl'] > df['baseline_total_pnl']).mean()),
    'agents_wins': int((df['agent_total_pnl'] > df['baseline_total_pnl']).sum()),
}
print(json.dumps(res, indent=2))
print('\n-- Top 10 seeds where agent outperformed baseline (seed, agent, baseline) --')
better = df[df['agent_total_pnl'] > df['baseline_total_pnl']].sort_values('agent_total_pnl', ascending=False)
print(better[['seed','agent_total_pnl','baseline_total_pnl']].head(10).to_string(index=False))
