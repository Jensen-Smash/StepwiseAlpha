"""比较风险控制消融前后与沪深 300 指数的绩效。"""

from pathlib import Path
import sys

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[3]))

from backtest.backtest import RETURN_OPEN_PRE_STEPWISE, load_market_data, run_optimized_backtest
from experiment.ablation.risk_control.ablation_risk_control import run_risk_control_ablation
from performance.performance import (
    BENCHMARK_NAME,
    INDEX,
    compare_performance,
    format_summary,
    plot_backtest,
    prepare_performance_inputs,
)


def main():
    forecasts = pd.read_parquet(RETURN_OPEN_PRE_STEPWISE)
    market = load_market_data()
    benchmark_open = pd.read_parquet(INDEX, columns=['trade_date', 'open']).set_index('trade_date')['open']

    print('开始回测消融前组合', flush=True)
    baseline = run_optimized_backtest(forecasts, market)
    print('开始回测消融后组合', flush=True)
    ablation = run_risk_control_ablation(forecasts, market)
    strategies = {'消融前': baseline['account_record'], '消融后': ablation['account_record']}

    accounts, nav, returns, drawdown, turnover = prepare_performance_inputs(strategies, benchmark_open)
    summary = compare_performance(accounts, nav, returns, drawdown, turnover)
    print(format_summary(summary), flush=True)
    plot_backtest(nav, drawdown, turnover, BENCHMARK_NAME, output_dir=OUTPUT_DIR, show=False)


if __name__ == '__main__':
    main()
