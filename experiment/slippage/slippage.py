"""比较不同滑点下的策略绩效。"""

from pathlib import Path
import sys

import pandas as pd

SLIPPAGE_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(SLIPPAGE_DIR.parents[1]))

from backtest.backtest import RETURN_OPEN_PRE_STEPWISE, load_market_data, run_optimized_backtest
from performance.performance import ACCOUNT_RECORD, report_performance


def main():
    strategies = {'基准（5 bp）': pd.read_parquet(ACCOUNT_RECORD)}
    forecasts = pd.read_parquet(RETURN_OPEN_PRE_STEPWISE)
    market = load_market_data()
    for bps in (10, 15):
        rate = bps / 10_000
        print(f'开始运行 {bps} bp 滑点回测', flush=True)
        results = run_optimized_backtest(forecasts, market, slippage_rates=(rate, rate))
        strategies[f'{bps} bp 滑点'] = results['account_record']

    report_performance(strategies, output_dir=SLIPPAGE_DIR)


if __name__ == '__main__':
    main()
