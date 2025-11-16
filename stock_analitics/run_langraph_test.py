"""
Run a quick non-interactive test of the Langraph adapter using the rules in `rules.md`.
Usage:
    python stock_analitics/run_langraph_test.py
"""
import os
import sys
from pathlib import Path

# ensure repo modules importable
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

import langraph_agent
import rule_agent

# --- Load rules.md (for reference) ---
RULES_PATH = ROOT / 'rules.md'
if RULES_PATH.exists():
    print(f"Loaded rules file: {RULES_PATH}\n")
    print(RULES_PATH.read_text())
else:
    print("rules.md not found; continuing with built-in rule logic\n")

# --- Create sample price series ---
def make_sample_price_series():
    dates = pd.date_range('2025-01-01', '2025-12-31', freq='D')
    np.random.seed(0)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates)

price_series = make_sample_price_series()

# --- Run the Langraph adapter ---
agent = langraph_agent.create_agent(config=None)
rules_df, pnl_cum, metrics = agent.run(price_series)

print('\n=== Langraph Agent Metrics ===')
for k, v in metrics.items():
    print(f"{k}: {v}")

print('\n=== PnL cumulative tail ===')
print(pnl_cum.tail(5))

print('\n=== Signals sample (tail) ===')
cols = ['close', 'sma_7', 'lwma_144', 'sma_400', 'rule_signal']
for c in cols:
    if c not in rules_df.columns:
        cols.remove(c)
print(rules_df[cols].tail(10))

# --- Cross-check with local rule implementation ---
local_df = rule_agent.apply_rules(price_series)

if 'rule_signal' in local_df.columns and 'rule_signal' in rules_df.columns:
    # Compare last 20 signals
    comp = local_df['rule_signal'].tail(20).reset_index(drop=True).astype(int).eq(
        rules_df['rule_signal'].tail(20).reset_index(drop=True).astype(int)
    )
    eq_count = comp.sum()
    print(f"\nSignal match in last 20 rows: {eq_count}/20")
else:
    print('\nCould not compare signals: missing `rule_signal` column.')

print('\nDone.')
