import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Ensure the package path allows importing modules from stock_analitics
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import langraph_agent


def make_sample_price_series():
    dates = pd.date_range('2025-01-01', '2025-12-31', freq='D')
    np.random.seed(0)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 2)
    return pd.Series(prices, index=dates)


def test_langraph_agent_runs_and_returns_expected_types():
    price_series = make_sample_price_series()

    ag = langraph_agent.create_agent(config=None)
    rules_df, pnl_cum, metrics = ag.run(price_series)

    # Basic type checks
    assert hasattr(rules_df, 'shape') and rules_df.shape[0] > 0
    assert hasattr(pnl_cum, 'dtype')
    assert isinstance(metrics, dict)

    # Check expected keys in metrics
    assert 'total_pnl' in metrics

    # Print a short sample so the test output shows useful info
    print('\nSample metrics:', metrics)
    print('\nSignals sample (tail 3):')
    print(rules_df[['close', 'sma_7', 'lwma_144', 'sma_400', 'rule_signal']].tail(3))
