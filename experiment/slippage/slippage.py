"""Run the 10 bp and 20 bp slippage scenarios and plot them against the baseline."""

from pathlib import Path
import sys

import pandas as pd

SLIPPAGE_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(SLIPPAGE_DIR.parents[1]))

from backtest.backtest import RETURN_OPEN_PRE_STEPWISE, load_market_data, run_optimized_backtest
from performance.performance import (
    ACCOUNT_RECORD,
    BENCHMARK_NAME,
    INDEX,
    compare_performance,
    format_summary,
    plot_backtest,
    prepare_performance_inputs,
)


def main():
    strategies = {'基准（5 bp）': pd.read_parquet(ACCOUNT_RECORD)}
    benchmark_open = pd.read_parquet(INDEX, columns=['trade_date', 'open']).set_index('trade_date')['open']
    forecasts = pd.read_parquet(RETURN_OPEN_PRE_STEPWISE)
    market = load_market_data()
    for bps in (10, 20):
        rate = bps / 10_000
        print(f'开始运行 {bps} bp 滑点回测', flush=True)
        results = run_optimized_backtest(forecasts, market, slippage_rates=(rate, rate))
        strategies[f'{bps} bp 滑点'] = results['account_record']

    accounts, nav, returns, drawdown, turnover = prepare_performance_inputs(strategies, benchmark_open)
    summary = compare_performance(accounts, nav, returns, drawdown, turnover)
    summary.loc['累计滑点成本（元）'] = pd.Series({
        name: account['slippage_cost'].sum() for name, account in accounts.items()
    })
    print(format_summary(summary))
    plot_backtest(nav, drawdown, turnover, BENCHMARK_NAME, output_dir=SLIPPAGE_DIR, show=False)


if __name__ == '__main__':
    main()
