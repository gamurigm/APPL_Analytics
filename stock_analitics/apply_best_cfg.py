import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import optimize_params_tf as opt
import rule_agent
from pprint import pprint

def main():
    price_series = opt.load_price_series()
    # Best config from quick grid (top result)
    cfg = {'stop_buffer_pct': 0.0, 'min_hold': 1, 'max_hold': 30}
    print('Applying config:', cfg)
    rules_df, pnl_cum_agent, rules_metrics = rule_agent.run_agent(
        price_series,
        start_idx=0,
        end_idx=None,
        seed=42,
        n_positions=30,
        min_hold=cfg['min_hold'],
        max_hold=cfg['max_hold'],
        stop_buffer_pct=cfg['stop_buffer_pct']
    )
    print('Rules metrics keys:', list(rules_metrics.keys()) if rules_metrics else 'None')
    if rules_metrics:
        pprint({
            'total_pnl': rules_metrics.get('total_pnl'),
            'num_trades': rules_metrics.get('num_trades'),
            'win_rate': rules_metrics.get('win_rate'),
            'avg_trade_pnl': rules_metrics.get('avg_trade_pnl')
        })

if __name__ == '__main__':
    main()
