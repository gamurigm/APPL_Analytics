import pandas as pd
import numpy as np
from stock_analitics import rule_agent as ra

def make_uptrend(n=300):
    return pd.Series([100 + i*0.5 + np.sin(i/3.0) for i in range(n)])

def make_downtrend(n=300):
    return pd.Series([200 - i*0.5 + np.sin(i/4.0) for i in range(n)])

up = make_uptrend()
down = make_downtrend()

print('Testing uptrend:')
df_up, pnl_up, metrics_up = ra.run_agent(up, n_positions=20, seed=1, hold_until_indicator=False, hold_more=2, indicator_min_profit_pct=0.01, indicator_persist=2, adaptive_rr=True)
print('entry_signals:', int((df_up.get('entry_signal',0)!=0).sum()))
print('shorts count:', int((df_up.get('entry_signal',0)==-1).sum()))
print('metrics sample:', {k: metrics_up.get(k) for k in ['num_trades','total_pnl','win_rate']})

print('\nTesting downtrend:')
df_dn, pnl_dn, metrics_dn = ra.run_agent(down, n_positions=20, seed=1, hold_until_indicator=False, hold_more=2, indicator_min_profit_pct=0.01, indicator_persist=2, adaptive_rr=True)
print('entry_signals:', int((df_dn.get('entry_signal',0)!=0).sum()))
print('shorts count:', int((df_dn.get('entry_signal',0)==-1).sum()))
print('metrics sample:', {k: metrics_dn.get(k) for k in ['num_trades','total_pnl','win_rate']})

# Inspect trades for early indicator exits
print('\nInspecting indicator exits in uptrend (should be few/none with small profit):')
trades_up, _, _ = ra.generate_trades_from_signals(df_up, n_positions=20, min_hold=2, max_hold=12, seed=1, stop_buffer_pct=0.005, use_atr_stop=True, atr_multiplier=2.0, risk_reward_ratio=2.0, hold_until_indicator=False, indicator_min_profit_pct=0.01, indicator_persist=2, adaptive_rr=True)
if not trades_up.empty:
    print('indicator_exit count:', (trades_up['exit_reason']=='indicator_exit').sum())
    small_profit_exits = trades_up[(trades_up['exit_reason']=='indicator_exit') & (trades_up['return_pct']<1.0)]
    print('indicator exits with <1% profit:', len(small_profit_exits))
else:
    print('no trades generated in uptrend test')

print('\nDone')
