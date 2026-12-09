"""比较风险控制消融前后与沪深 300 指数的绩效。"""

from pathlib import Path
import sys

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(OUTPUT_DIR.parents[3]))

from performance.performance import (
    ACCOUNT_RECORD,
    BENCHMARK_NAME,
    INDEX,
    compare_performance,
    format_summary,
    plot_backtest,
    prepare_performance_inputs,
)

ABLATION_ACCOUNT_RECORD = OUTPUT_DIR.parent / 'ablation_risk_control_account_record.parquet'


def main():
    strategies = {
        '消融前': pd.read_parquet(ACCOUNT_RECORD),
        '消融后': pd.read_parquet(ABLATION_ACCOUNT_RECORD),
    }
    benchmark_open = pd.read_parquet(INDEX, columns=['trade_date', 'open']).set_index('trade_date')['open']
    accounts, nav, returns, drawdown, turnover = prepare_performance_inputs(strategies, benchmark_open)
    summary = compare_performance(accounts, nav, returns, drawdown, turnover)
    print(format_summary(summary), flush=True)
    plot_backtest(nav, drawdown, turnover, BENCHMARK_NAME, output_dir=OUTPUT_DIR, show=False)


if __name__ == '__main__':
    main()
