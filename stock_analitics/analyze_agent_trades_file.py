from diagnose_agent_vs_sim import load_price_series, run_single_experiment
import pandas as pd
import rule_agent

ps = load_price_series()
start_idx = ps.index.get_loc(ps.index[ps.index >= pd.Timestamp('2025-01-01')][0])

res = run_single_experiment(ps, start_idx, seed=42, n_positions=30, min_hold=1, max_hold=60, stop_buffer_pct=0.02)

price_slice = ps.iloc[start_idx:]
rules_df = rule_agent.apply_rules(price_slice)
trades_df_agent, realized_cum_agent, agent_metrics = rule_agent.generate_trades_from_signals(rules_df, n_positions=30, min_hold=1, max_hold=60, seed=42, stop_buffer_pct=0.02)

# Save outputs
trades_df_agent.to_csv('agent_trades_detail.csv', index=False)
with open('agent_trades_report.txt', 'w', encoding='utf-8') as f:
    f.write('Experiment summary:\n')
    f.write(str(res) + '\n\n')
    f.write('Agent trades head:\n')
    f.write(trades_df_agent.head(50).to_string(index=False))
    f.write('\n\nAgent trades PnL describe:\n')
    f.write(str(trades_df_agent['pnl'].describe()))
    f.write('\n\nStops hit count: ' + str(int(trades_df_agent['stop_hit'].sum())) + '\n')

print('Wrote agent_trades_detail.csv and agent_trades_report.txt')
