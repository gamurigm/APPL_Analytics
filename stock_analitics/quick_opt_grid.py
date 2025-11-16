import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import optimize_params_tf as opt

def find_best(price_series=None, n_positions=30):
    """Evaluate a small grid and return the best configuration dict.
    Also writes `diagnostic_quick_grid.csv` to the current folder.
    """
    ra = opt.get_rule_agent()
    if price_series is None:
        price_series = opt.load_price_series()
    stop_values = [0.0, 0.001, 0.005, 0.01, 0.02]
    hold_pairs = [(1,10),(1,30),(1,60)]
    grid = []
    for s in stop_values:
        for mi, ma in hold_pairs:
            grid.append({'stop_buffer_pct': s, 'min_hold': mi, 'max_hold': ma})
    results = []
    rules_df = ra.apply_rules(price_series)
    for cfg in grid:
        trades_df, _, metrics = ra.generate_trades_from_signals(
            rules_df, n_positions=n_positions, min_hold=int(cfg['min_hold']), max_hold=int(cfg['max_hold']), seed=42, stop_buffer_pct=float(cfg['stop_buffer_pct'])
        )
        total = float(trades_df['pnl'].sum()) if not trades_df.empty else 0.0
        results.append((cfg, total, len(trades_df)))
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    # save CSV
    import csv
    out = 'diagnostic_quick_grid.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stop_buffer_pct','min_hold','max_hold','total_pnl','n_trades'])
        for cfg, total, count in results_sorted:
            writer.writerow([cfg['stop_buffer_pct'], cfg['min_hold'], cfg['max_hold'], total, count])
    best_cfg = results_sorted[0][0] if results_sorted else None
    return best_cfg, results_sorted


def main():
    best, allr = find_best()
    print('Top results:')
    for cfg, total, count in allr[:5]:
        print(cfg, 'total_pnl=', total, 'n_trades=', count)
    print('Saved diagnostic_quick_grid.csv')


if __name__ == '__main__':
    main()
