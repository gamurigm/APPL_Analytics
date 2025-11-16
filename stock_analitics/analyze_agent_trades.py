from diagnose_agent_vs_sim import load_price_series, run_single_experiment
import pandas as pd
import rule_agent

ps = load_price_series()
start_idx = ps.index.get_loc(ps.index[ps.index >= pd.Timestamp('2025-01-01')][0])

res = run_single_experiment(ps, start_idx, seed=42, n_positions=30, min_hold=1, max_hold=60, stop_buffer_pct=0.02)
print('Experiment summary:')
print(res)

# Build trades_df_agent
price_slice = ps.iloc[start_idx:]
rules_df = rule_agent.apply_rules(price_slice)
trades_df_agent, realized_cum_agent, agent_metrics = rule_agent.generate_trades_from_signals(rules_df, n_positions=30, min_hold=1, max_hold=60, seed=42, stop_buffer_pct=0.02)

print('\nAgent trades head:')
print(trades_df_agent.head(20).to_string(index=False))

print('\nAgent trades PnL describe:')
print(trades_df_agent['pnl'].describe())

print('\nStops hit count:', trades_df_agent['stop_hit'].sum())

# Save for inspection
trades_df_agent.to_csv('agent_trades_detail.csv', index=False)
print('\nSaved detailed agent trades to agent_trades_detail.csv')
