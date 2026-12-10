"""回测去除协方差风险和个股权重平方和惩罚的逐步回归组合。"""

from pathlib import Path
import sys

import pandas as pd

RESULTS = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(RESULTS.parents[2]))

from backtest.backtest import RETURN_OPEN_PRE_STEPWISE, load_market_data, run_optimized_backtest


def main():
    market = load_market_data()
    forecasts = pd.read_parquet(RETURN_OPEN_PRE_STEPWISE)
    result = run_optimized_backtest(
        forecasts, market, risk_lambda=0.0, weight_l2_lambda=0.0,
    )
    for table_name, table in result.items():
        table.to_parquet(RESULTS / f'ablation_risk_control_{table_name}.parquet', index=False)


if __name__ == "__main__":
    main()
